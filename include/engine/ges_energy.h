// GES — GPU Energy Super: device energy monitor (NVML, Windows x64).
//
// nvml.dll is loaded dynamically at run time (LoadLibraryW + GetProcAddress):
// there is no import library and no nvml.h dependency.  When NVML or a GPU is
// unavailable every entry point degrades gracefully instead of throwing:
// NvmlMonitor::open() returns false, available() is false and error() carries a
// clear message (DLL load / symbol lookup failures include the Win32 error
// code and its symbolic name).  Non-Windows builds compile to a stub whose
// open() always fails with an explanatory error.
//
// The primary energy path is power sampling + EnergyIntegrator (trapezoid
// integration over the sample timestamps, last value held between samples and
// when closing the trailing interval).  nvmlDeviceGetTotalEnergyConsumption is
// an optional hardware counter (total_energy_j / has_total_energy) and is
// reported only when the driver supports it and permits the query.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ges {

// One device reading.  Fields other than timestamp_us and error are meaningful
// only when ok == true.  On failure ok is false, error is non-empty and any
// metrics collected before the failing NVML call may be left populated.
struct EnergySample {
  bool ok = false;
  uint64_t timestamp_us = 0;   // steady-clock monotonic microseconds (epoch unspecified)
  double power_w = 0.0;        // board power draw, W (NVML reports mW)
  double temp_c = 0.0;         // GPU die temperature, degrees C
  double sm_util_pct = 0.0;    // GPU/SM utilisation, 0..100
  double mem_util_pct = 0.0;   // memory-controller utilisation, 0..100
  double mem_used_mb = 0.0;    // used device memory, MiB (NVML reports bytes / 1024^2)
  double mem_total_mb = 0.0;   // total device memory, MiB
  double total_energy_j = 0.0; // optional NVML total-energy counter, J (counter is mJ)
  bool has_total_energy = false;
  std::string error;
};

// Monotonic timestamp source used to stamp samples: steady_clock microseconds.
// The epoch is unspecified; only differences are meaningful.
uint64_t energy_now_us();

// ---------------------------------------------------------------------------
// NvmlMonitor — dynamic NVML device probe (Windows; stub elsewhere).
// ---------------------------------------------------------------------------
// A monitor is not copyable.  Its getters return references into the instance,
// so do not call open()/sample()/close() on one monitor from two threads at the
// same time.  Separate monitors (and separate devices) may coexist: NVML is
// initialised process-wide with a reference count (nvmlInit by the first
// successful open(), nvmlShutdown by the close()/destructor of the last open
// monitor).
class NvmlMonitor {
 public:
  NvmlMonitor();
  ~NvmlMonitor();
  NvmlMonitor(const NvmlMonitor&) = delete;
  NvmlMonitor& operator=(const NvmlMonitor&) = delete;

  // Bind to device_index.  Calling open() on an already open monitor closes the
  // old binding first.  Never throws: returns false on any failure, after
  // which available() == false and error() explains why.  On success error()
  // is empty.  Negative indices and indices >= the NVML device count fail.
  bool open(int device_index = 0) noexcept;

  // Release the device binding and this monitor's NVML reference.  Idempotent;
  // clears error() and device metadata.
  void close() noexcept;

  bool available() const noexcept;

  // Read one sample: power (mW -> W), GPU temperature, utilisation rates,
  // memory info and, when supported, the optional total-energy counter.  Power,
  // temperature, utilisation and memory are required: if any of those calls
  // fails the sample is not ok (out.ok == false, out.error set, error() set)
  // and false is returned.  The total-energy counter is best effort and never
  // makes a sample fail.  `out` is reset first; it is stamped with
  // energy_now_us() even on failure.  Never throws.
  bool sample(EnergySample& out) noexcept;

  // Last error; empty after a successful open()/sample() or close().
  const std::string& error() const noexcept;
  // NVML device name (empty until a successful open()).
  const std::string& device_name() const noexcept;
  // Bound device index, or -1 when not open.
  int device_index() const noexcept;

  // Optional metadata gathered at open(); empty when the driver does not
  // export the corresponding query.
  const std::string& driver_version() const noexcept;
  const std::string& nvml_version() const noexcept;
  // The path/name passed to LoadLibraryW for the currently bound NVML DLL.
  const std::string& dll_path() const noexcept;

  // True when the last successful sample returned the hardware total-energy
  // counter.  total_energy_error() explains why the optional counter is not
  // available (empty while it works or before the first sample).
  bool has_total_energy() const noexcept;
  const std::string& total_energy_error() const noexcept;

  // Override the DLL to load for subsequent open() calls (empty restores the
  // default lookup).  Precedence: this override, then the GES_NVML_DLL
  // environment variable, then the default candidates
  //   <System32>\nvml.dll, "nvml.dll" (Windows search path),
  //   %ProgramFiles%\NVIDIA Corporation\NVSMI\nvml.dll.
  // An explicit override is authoritative: no default candidate is tried when
  // it fails.  An override only takes effect the next time the DLL is loaded
  // (i.e. after every monitor has been closed).
  static void set_dll_path_override(const std::string& path) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// EnergyIntegrator — pure-logic power integration (no GPU required).
// ---------------------------------------------------------------------------
// Each accepted add(power, t) integrates the trapezoid between the previous
// accepted sample and this one:
//     E += 0.5 * (P_prev + P) * (t - t_prev)
// so constant 100 W sampled at t = 0, 1 s, 2 s yields 200 J.  The last value
// is held between samples; energy_j_held_at(t) closes the trailing open
// interval at the most recent power.
//
// Rules:
//  * the first accepted sample only establishes the baseline (0 J, last_power_w);
//  * non-finite (NaN, +/-Inf) or negative power is rejected and changes nothing;
//  * a timestamp earlier than the previous accepted one is rejected and
//    changes nothing (that segment is ignored: no energy, no re-anchoring, so
//    a later accepted sample never double-counts the same interval);
//  * an equal timestamp adds no energy but accepts the sample and re-anchors
//    the power used by the next interval;
//  * a sample whose integration would overflow to a non-finite energy is
//    rejected and changes nothing;
//  * sample_count() counts accepted samples; rejected_count() counts the
//    ignored ones.  last_power_w() is 0 before the first accepted sample.
class EnergyIntegrator {
 public:
  EnergyIntegrator() = default;

  // Feed one reading at timestamp_us (monotonic microseconds).  Returns true
  // when accepted, false when rejected as invalid (state is unchanged).
  bool add(double power_w, uint64_t timestamp_us);

  double energy_j() const;       // trapezoid energy of accepted samples, J
  double last_power_w() const;   // most recent accepted power, W (0 before first)
  uint64_t sample_count() const; // accepted samples
  uint64_t rejected_count() const;  // invalid power / backwards timestamp / overflow
  bool has_last() const;
  uint64_t first_timestamp_us() const;  // 0 before first accepted sample
  uint64_t last_timestamp_us() const;   // 0 before first accepted sample

  // energy_j() plus the last value held forward from the last accepted sample
  // to timestamp_us: E + last_power_w * max(0, ts - last_ts) / 1e6.  Does not
  // mutate the integrator.  Returns 0 (energy_j()) before any accepted sample.
  double energy_j_held_at(uint64_t timestamp_us) const;

  void reset();

 private:
  bool has_last_ = false;
  uint64_t first_ts_us_ = 0;
  uint64_t last_ts_us_ = 0;
  double last_power_w_ = 0.0;
  double energy_j_ = 0.0;
  uint64_t sample_count_ = 0;
  uint64_t rejected_count_ = 0;
};

// ---------------------------------------------------------------------------
// GesEnergySnapshot / EnergyAccumulator — running summary for runner logs.
// ---------------------------------------------------------------------------
struct GesEnergySnapshot {
  bool available = false;    // at least one valid sample was accumulated
  uint64_t sample_count = 0;
  double energy_j = 0.0;     // trapezoid energy of the accepted samples
  double avg_power_w = 0.0;  // time-weighted energy/duration; single sample = its power
  double peak_power_w = 0.0;
  double last_power_w = 0.0;
  double duration_s = 0.0;   // last_timestamp - first_timestamp, seconds
};

// Accumulates samples into a running GesEnergySnapshot.  Only accepted samples
// count: sample.ok == false, non-finite/negative power and backwards
// timestamps are ignored (matching EnergyIntegrator::add).  The average power
// is time-weighted (energy / duration); when all accepted samples share one
// timestamp it falls back to the arithmetic mean of their powers.
class EnergyAccumulator {
 public:
  EnergyAccumulator() = default;

  // Returns true when the sample was accepted.  !sample.ok is ignored.
  bool add(const EnergySample& sample);
  // Raw power/timestamp overload; returns true when accepted.
  bool add(double power_w, uint64_t timestamp_us);
  void reset();

  const GesEnergySnapshot& snapshot() const;
  const EnergyIntegrator& integrator() const;

 private:
  EnergyIntegrator integrator_;
  double peak_power_w_ = 0.0;
  double power_sum_w_ = 0.0;
  mutable GesEnergySnapshot snapshot_;
};

// Compact single-line JSON (no trailing newline).  Non-finite doubles are
// emitted as null so the output is always valid JSON; error strings are
// escaped.  Both functions never throw on valid input.
std::string energy_sample_json(const EnergySample& sample);
std::string energy_snapshot_json(const GesEnergySnapshot& snapshot);

}  // namespace ges
