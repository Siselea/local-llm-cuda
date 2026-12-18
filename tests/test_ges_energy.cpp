// test_ges_energy.cpp — tests for the GES Energy Monitor.
//
//  * ges::EnergyIntegrator / ges::EnergyAccumulator: pure-logic tests that run
//    everywhere (trapezoid integration, irregular intervals, reset, backwards
//    timestamps, NaN/negative power, overflow, empty state, JSON).
//  * ges::NvmlMonitor: negative paths (bad device index, bad DLL path, closed
//    monitor) always run; the live NVML probe runs only when NVML is available
//    (prints SKIP and still exits 0 otherwise).
#include "engine/ges_energy.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <chrono>
#include <thread>
#endif

static int g_checks = 0;
static int g_fails = 0;
static bool g_live_skipped = false;

#define CHECK(cond)                                                               \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(cond)) {                                                                \
      ++g_fails;                                                                  \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
    }                                                                             \
  } while (0)

#define CHECK_NEAR(actual, expected, tol)                                         \
  do {                                                                            \
    ++g_checks;                                                                   \
    const double actual_ = (actual);                                              \
    const double expected_ = (expected);                                          \
    if (!(std::fabs(actual_ - expected_) <= (tol))) {                             \
      ++g_fails;                                                                  \
      std::printf("FAIL %s:%d: %s ~= %s (got %.9f, want %.9f, tol %g)\n",         \
                  __FILE__, __LINE__, #actual, #expected, actual_, expected_,     \
                  (double)(tol));                                                 \
    }                                                                             \
  } while (0)

static bool contains(const std::string& text, const char* needle) {
  return text.find(needle) != std::string::npos;
}

static void sleep_ms(int ms) {
#ifdef _WIN32
  Sleep(static_cast<DWORD>(ms));
#else
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
#endif
}

static void print_sample(const char* tag, const ges::EnergySample& s) {
  std::printf("%s: ok=%d timestamp_us=%llu power_w=%.3f temp_c=%.1f sm_util_pct=%.1f mem_util_pct=%.1f mem_used_mb=%.1f mem_total_mb=%.1f ",
              tag, s.ok ? 1 : 0, static_cast<unsigned long long>(s.timestamp_us),
              s.power_w, s.temp_c, s.sm_util_pct, s.mem_util_pct,
              s.mem_used_mb, s.mem_total_mb);
  if (s.has_total_energy) {
    std::printf("total_energy_j=%.3f\n", s.total_energy_j);
  } else {
    std::printf("total_energy_j=n/a\n");
  }
}

// ---------------------------------------------------------------------------
// Pure logic: EnergyIntegrator
// ---------------------------------------------------------------------------

static void test_integrator_basics() {
  // --- empty integrator ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.sample_count() == 0);
    CHECK(integ.rejected_count() == 0);
    CHECK(!integ.has_last());
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);
    CHECK_NEAR(integ.last_power_w(), 0.0, 1e-12);
    CHECK(integ.first_timestamp_us() == 0);
    CHECK(integ.last_timestamp_us() == 0);
    CHECK_NEAR(integ.energy_j_held_at(5'000'000), 0.0, 1e-12);
    CHECK(integ.add(0.0, 100));  // 0 W is a valid reading
    CHECK(integ.sample_count() == 1);
    CHECK(integ.has_last());
    CHECK(integ.first_timestamp_us() == 100);
    CHECK(integ.last_timestamp_us() == 100);
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);
    CHECK(integ.add(10.0, 1'000'100));  // 1 s at avg 5 W = 5 J
    CHECK_NEAR(integ.energy_j(), 5.0, 1e-9);
    integ.reset();
    CHECK(!integ.has_last());
    // Invalid readings must not create a baseline.
    CHECK(!integ.add(std::numeric_limits<double>::quiet_NaN(), 0));
    CHECK(!integ.add(-5.0, 0));
    CHECK(integ.sample_count() == 0);
    CHECK(integ.rejected_count() == 2);
    CHECK(!integ.has_last());
    CHECK(integ.first_timestamp_us() == 0);
    CHECK(integ.last_timestamp_us() == 0);
    CHECK_NEAR(integ.last_power_w(), 0.0, 1e-12);
  }

  // --- 100 W for 2 s = 200 J (samples at 0, 1 s, 2 s) ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 0));
    CHECK(integ.has_last());
    CHECK(integ.sample_count() == 1);
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);  // first sample is only the baseline
    CHECK_NEAR(integ.last_power_w(), 100.0, 1e-12);
    CHECK(integ.first_timestamp_us() == 0);
    CHECK(integ.last_timestamp_us() == 0);

    CHECK(integ.add(100.0, 1'000'000));
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);
    CHECK(integ.sample_count() == 2);
    CHECK(integ.last_timestamp_us() == 1'000'000);
    CHECK(integ.first_timestamp_us() == 0);

    // Last value held forward: 1 s more at 100 W would be 200 J, non-mutating.
    CHECK_NEAR(integ.energy_j_held_at(2'000'000), 200.0, 1e-9);
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);

    CHECK(integ.add(100.0, 2'000'000));
    CHECK_NEAR(integ.energy_j(), 200.0, 1e-9);
    CHECK(integ.sample_count() == 3);
    CHECK(integ.rejected_count() == 0);

    // Holding the last value for 2 s more: 200 J + 100 W * 2 s = 400 J.
    CHECK_NEAR(integ.energy_j_held_at(4'000'000), 400.0, 1e-9);
    // A time before the last accepted sample never subtracts energy.
    CHECK_NEAR(integ.energy_j_held_at(1'000'000), 200.0, 1e-9);
    CHECK_NEAR(integ.energy_j(), 200.0, 1e-9);
    CHECK(integ.sample_count() == 3);
  }

  // --- zero elapsed time: accepted, no energy, re-anchors the power ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 1'000'000));
    CHECK(integ.add(200.0, 1'000'000));
    CHECK(integ.sample_count() == 2);
    CHECK(integ.rejected_count() == 0);
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);
    CHECK_NEAR(integ.last_power_w(), 200.0, 1e-12);
    CHECK(integ.add(200.0, 2'000'000));  // 1 s at 200 W
    CHECK_NEAR(integ.energy_j(), 200.0, 1e-9);
    CHECK(integ.sample_count() == 3);
  }
}

static void test_integrator_irregular_and_errors() {
  // --- irregular intervals + trapezoids ---
  // t=0: 50 W, t=0.25 s: 100 W, t=1.0 s: 100 W, t=2.5 s: 0 W
  //   0.00 -> 0.25 s: avg 75 W  * 0.25 s = 18.75 J
  //   0.25 -> 1.00 s: avg 100 W * 0.75 s = 75.00 J
  //   1.00 -> 2.50 s: avg 50 W  * 1.50 s = 75.00 J   total 168.75 J
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(50.0, 0));
    CHECK(integ.add(100.0, 250'000));
    CHECK_NEAR(integ.energy_j(), 18.75, 1e-9);
    CHECK(integ.add(100.0, 1'000'000));
    CHECK_NEAR(integ.energy_j(), 93.75, 1e-9);
    CHECK(integ.add(0.0, 2'500'000));  // 0 W is valid
    CHECK_NEAR(integ.energy_j(), 168.75, 1e-9);
    CHECK(integ.sample_count() == 4);
    CHECK(integ.rejected_count() == 0);
    CHECK(integ.first_timestamp_us() == 0);
    CHECK(integ.last_timestamp_us() == 2'500'000);
    CHECK_NEAR(integ.last_power_w(), 0.0, 1e-12);
    // Trailing interval held at the last (0 W) value adds no energy.
    CHECK_NEAR(integ.energy_j_held_at(10'000'000), 168.75, 1e-9);
  }

  // --- microsecond resolution: 10 W over 500 us = 0.005 J ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(10.0, 0));
    CHECK(integ.add(10.0, 500));
    CHECK_NEAR(integ.energy_j(), 0.005, 1e-12);
    CHECK_NEAR(integ.energy_j_held_at(1'500), 0.015, 1e-12);
  }

  // --- backwards timestamp: whole reading ignored, state unchanged ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 1'000'000));
    CHECK(integ.add(100.0, 2'000'000));  // 100 J
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);

    CHECK(!integ.add(500.0, 1'500'000));  // goes backwards: ignored entirely
    CHECK(integ.sample_count() == 2);
    CHECK(integ.rejected_count() == 1);
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);
    CHECK_NEAR(integ.last_power_w(), 100.0, 1e-12);
    CHECK(integ.last_timestamp_us() == 2'000'000);

    // Next valid sample integrates only from the last accepted anchor:
    // 1 s at avg (100+200)/2 = 150 W -> +150 J.  No double counting.
    CHECK(integ.add(200.0, 3'000'000));
    CHECK_NEAR(integ.energy_j(), 250.0, 1e-9);
    CHECK(integ.sample_count() == 3);
    CHECK(integ.rejected_count() == 1);

    // One microsecond backwards and a full rollback to zero are both rejected.
    CHECK(!integ.add(200.0, 2'999'999));
    CHECK(!integ.add(200.0, 0));
    CHECK_NEAR(integ.energy_j(), 250.0, 1e-9);
    CHECK(integ.sample_count() == 3);
    CHECK(integ.rejected_count() == 3);
    CHECK(integ.last_timestamp_us() == 3'000'000);
  }

  // --- NaN / negative / infinite power is rejected without poisoning ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 0));
    CHECK(integ.add(100.0, 1'000'000));  // 100 J
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    CHECK(!integ.add(nan, 2'000'000));
    CHECK(!integ.add(-1.0, 2'000'000));
    CHECK(!integ.add(inf, 2'000'000));
    CHECK(!integ.add(-inf, 2'000'000));
    CHECK(!integ.add(-0.001, 2'000'000));
    CHECK(integ.sample_count() == 2);
    CHECK(integ.rejected_count() == 5);
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);
    CHECK_NEAR(integ.last_power_w(), 100.0, 1e-12);
    CHECK(integ.last_timestamp_us() == 1'000'000);
    CHECK(std::isfinite(integ.energy_j()));
    CHECK(std::isfinite(integ.last_power_w()));

    // The rejected readings left the anchor intact: the next valid sample is
    // integrated over 1 s at avg (100+200)/2 = 150 W -> +150 J.
    CHECK(integ.add(200.0, 2'000'000));
    CHECK_NEAR(integ.energy_j(), 250.0, 1e-9);
    CHECK(integ.sample_count() == 3);
    CHECK(integ.rejected_count() == 5);
  }

  // --- overflow to non-finite energy is rejected without poisoning ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 0));
    CHECK(integ.add(100.0, 1'000'000));  // 100 J
    CHECK(!integ.add(1e308, 1'001'000'000'000ULL));  // would overflow to inf
    CHECK(integ.sample_count() == 2);
    CHECK(integ.rejected_count() == 1);
    CHECK_NEAR(integ.energy_j(), 100.0, 1e-9);
    CHECK_NEAR(integ.last_power_w(), 100.0, 1e-12);
    CHECK(integ.last_timestamp_us() == 1'000'000);
    CHECK(std::isfinite(integ.energy_j()));

    // A later normal sample integrates from the last accepted anchor.
    CHECK(integ.add(100.0, 2'000'000));
    CHECK_NEAR(integ.energy_j(), 200.0, 1e-9);
    CHECK(integ.sample_count() == 3);
  }

  // --- reset: everything returns to the empty state ---
  {
    ges::EnergyIntegrator integ;
    CHECK(integ.add(100.0, 5'000'000));
    CHECK(integ.add(100.0, 7'000'000));   // 200 J
    CHECK(!integ.add(100.0, 6'000'000));  // rejected
    CHECK_NEAR(integ.energy_j(), 200.0, 1e-9);
    integ.reset();
    CHECK(!integ.has_last());
    CHECK(integ.sample_count() == 0);
    CHECK(integ.rejected_count() == 0);
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);
    CHECK_NEAR(integ.last_power_w(), 0.0, 1e-12);
    CHECK(integ.first_timestamp_us() == 0);
    CHECK(integ.last_timestamp_us() == 0);
    CHECK_NEAR(integ.energy_j_held_at(100'000'000), 0.0, 1e-12);

    // A timestamp smaller than the pre-reset one is now a fresh baseline.
    CHECK(integ.add(50.0, 10));
    CHECK(integ.sample_count() == 1);
    CHECK(integ.first_timestamp_us() == 10);
    CHECK(integ.last_timestamp_us() == 10);
    CHECK_NEAR(integ.energy_j(), 0.0, 1e-12);
    CHECK_NEAR(integ.last_power_w(), 50.0, 1e-12);
    CHECK(integ.add(50.0, 1'000'010));  // 1 s at 50 W
    CHECK_NEAR(integ.energy_j(), 50.0, 1e-9);
    CHECK(integ.sample_count() == 2);
    CHECK(integ.rejected_count() == 0);
  }
}

// ---------------------------------------------------------------------------
// Pure logic: EnergyAccumulator / GesEnergySnapshot
// ---------------------------------------------------------------------------

static ges::EnergySample make_sample(bool ok, double power_w, uint64_t ts) {
  ges::EnergySample sample;
  sample.ok = ok;
  sample.power_w = power_w;
  sample.timestamp_us = ts;
  return sample;
}

static void test_accumulator() {
  {
    ges::EnergyAccumulator acc;
    const ges::GesEnergySnapshot empty = acc.snapshot();
    CHECK(!empty.available);
    CHECK(empty.sample_count == 0);
    CHECK_NEAR(empty.energy_j, 0.0, 1e-12);
    CHECK_NEAR(empty.avg_power_w, 0.0, 1e-12);
    CHECK_NEAR(empty.peak_power_w, 0.0, 1e-12);
    CHECK_NEAR(empty.last_power_w, 0.0, 1e-12);
    CHECK_NEAR(empty.duration_s, 0.0, 1e-12);
    CHECK(acc.integrator().sample_count() == 0);
  }

  // Same readings as the irregular-interval test: 168.75 J over 2.5 s.
  {
    ges::EnergyAccumulator acc;
    CHECK(acc.add(make_sample(true, 50.0, 0)));
    CHECK(acc.add(make_sample(true, 100.0, 250'000)));
    CHECK(acc.add(make_sample(true, 100.0, 1'000'000)));
    CHECK(acc.add(make_sample(true, 0.0, 2'500'000)));

    const ges::GesEnergySnapshot snap = acc.snapshot();
    CHECK(snap.available);
    CHECK(snap.sample_count == 4);
    CHECK_NEAR(snap.energy_j, 168.75, 1e-9);
    CHECK_NEAR(snap.avg_power_w, 67.5, 1e-9);  // time-weighted: 168.75 J / 2.5 s
    CHECK_NEAR(snap.peak_power_w, 100.0, 1e-12);
    CHECK_NEAR(snap.last_power_w, 0.0, 1e-12);
    CHECK_NEAR(snap.duration_s, 2.5, 1e-12);
    CHECK_NEAR(acc.integrator().energy_j(), snap.energy_j, 1e-12);
    CHECK(acc.integrator().rejected_count() == 0);

    // Ignored inputs: ok=false sample, raw NaN, negative power, backwards ts.
    CHECK(!acc.add(make_sample(false, 999.0, 3'000'000)));
    CHECK(!acc.add(std::numeric_limits<double>::quiet_NaN(), 3'000'000));
    CHECK(!acc.add(-5.0, 3'000'000));
    CHECK(!acc.add(100.0, 2'000'000));
    const ges::GesEnergySnapshot unchanged = acc.snapshot();
    CHECK(unchanged.sample_count == 4);
    CHECK_NEAR(unchanged.energy_j, 168.75, 1e-9);
    CHECK_NEAR(unchanged.peak_power_w, 100.0, 1e-12);
    CHECK_NEAR(unchanged.duration_s, 2.5, 1e-12);
    CHECK(acc.integrator().rejected_count() == 3);
  }

  // Single sample: energy 0, duration 0, average = the sample's own power.
  {
    ges::EnergyAccumulator acc;
    CHECK(acc.add(make_sample(true, 42.0, 123)));
    const ges::GesEnergySnapshot one = acc.snapshot();
    CHECK(one.available);
    CHECK(one.sample_count == 1);
    CHECK_NEAR(one.energy_j, 0.0, 1e-12);
    CHECK_NEAR(one.avg_power_w, 42.0, 1e-12);
    CHECK_NEAR(one.peak_power_w, 42.0, 1e-12);
    CHECK_NEAR(one.last_power_w, 42.0, 1e-12);
    CHECK_NEAR(one.duration_s, 0.0, 1e-12);
  }

  // Several samples sharing one timestamp: arithmetic mean, zero duration.
  {
    ges::EnergyAccumulator acc;
    CHECK(acc.add(make_sample(true, 10.0, 500)));
    CHECK(acc.add(make_sample(true, 30.0, 500)));
    const ges::GesEnergySnapshot same_ts = acc.snapshot();
    CHECK(same_ts.available);
    CHECK(same_ts.sample_count == 2);
    CHECK_NEAR(same_ts.duration_s, 0.0, 1e-12);
    CHECK_NEAR(same_ts.energy_j, 0.0, 1e-12);
    CHECK_NEAR(same_ts.avg_power_w, 20.0, 1e-12);
    CHECK_NEAR(same_ts.peak_power_w, 30.0, 1e-12);
    CHECK_NEAR(same_ts.last_power_w, 30.0, 1e-12);
  }

  // Constant 100 W over 2 s: 200 J, avg 100 W, peak 100 W; then reset.
  {
    ges::EnergyAccumulator acc;
    CHECK(acc.add(100.0, 0));
    CHECK(acc.add(100.0, 2'000'000));
    const ges::GesEnergySnapshot snap = acc.snapshot();
    CHECK(snap.sample_count == 2);
    CHECK_NEAR(snap.energy_j, 200.0, 1e-9);
    CHECK_NEAR(snap.avg_power_w, 100.0, 1e-9);
    CHECK_NEAR(snap.peak_power_w, 100.0, 1e-12);
    CHECK_NEAR(snap.last_power_w, 100.0, 1e-12);
    CHECK_NEAR(snap.duration_s, 2.0, 1e-12);

    acc.reset();
    const ges::GesEnergySnapshot cleared = acc.snapshot();
    CHECK(!cleared.available);
    CHECK(cleared.sample_count == 0);
    CHECK_NEAR(cleared.energy_j, 0.0, 1e-12);
    CHECK_NEAR(cleared.avg_power_w, 0.0, 1e-12);
    CHECK_NEAR(cleared.peak_power_w, 0.0, 1e-12);
    CHECK_NEAR(cleared.last_power_w, 0.0, 1e-12);
    CHECK_NEAR(cleared.duration_s, 0.0, 1e-12);
    CHECK(acc.integrator().rejected_count() == 0);
  }
}

static void test_json() {
  ges::EnergySample sample;
  sample.ok = true;
  sample.timestamp_us = 123456789ULL;
  sample.power_w = 123.456;
  sample.temp_c = 45.5;
  sample.sm_util_pct = 17.0;
  sample.mem_util_pct = 3.0;
  sample.mem_used_mb = 2048.0;
  sample.mem_total_mb = 12288.0;
  sample.total_energy_j = 98765.4321;
  sample.has_total_energy = true;

  const std::string json = ges::energy_sample_json(sample);
  CHECK(!json.empty());
  CHECK(json.front() == '{');
  CHECK(json.back() == '}');
  CHECK(json.rfind("{\"ok\":true,\"timestamp_us\":123456789,\"power_w\":123.456,", 0) == 0);
  CHECK(contains(json, "\"temp_c\":45.500"));
  CHECK(contains(json, "\"sm_util_pct\":17.000"));
  CHECK(contains(json, "\"mem_util_pct\":3.000"));
  CHECK(contains(json, "\"mem_used_mb\":2048.000"));
  CHECK(contains(json, "\"mem_total_mb\":12288.000"));
  CHECK(contains(json, "\"total_energy_j\":98765.432"));
  CHECK(contains(json, "\"has_total_energy\":true"));
  CHECK(contains(json, "\"error\":\"\""));
  CHECK(!contains(json, "\n"));

  // Error text is escaped for JSON.
  sample.ok = false;
  sample.error = "line1\nline \"quoted\" \\ path\tend";
  const std::string j2 = ges::energy_sample_json(sample);
  CHECK(contains(j2, "\"ok\":false"));
  CHECK(contains(j2, "\"error\":\"line1\\nline \\\"quoted\\\" \\\\ path\\tend\""));

  // Non-finite numbers become null so the output stays valid JSON.
  ges::EnergySample bad;
  bad.ok = false;
  bad.timestamp_us = 7;
  bad.power_w = std::numeric_limits<double>::quiet_NaN();
  bad.temp_c = std::numeric_limits<double>::infinity();
  bad.error = "x";
  const std::string j3 = ges::energy_sample_json(bad);
  CHECK(contains(j3, "\"timestamp_us\":7"));
  CHECK(contains(j3, "\"power_w\":null"));
  CHECK(contains(j3, "\"temp_c\":null"));
  CHECK(contains(j3, "\"has_total_energy\":false"));
  CHECK(contains(j3, "\"error\":\"x\""));
  CHECK(!contains(j3, "nan"));
  CHECK(!contains(j3, "inf"));

  ges::GesEnergySnapshot snap;
  snap.available = true;
  snap.sample_count = 4;
  snap.energy_j = 168.75;
  snap.avg_power_w = 67.5;
  snap.peak_power_w = 100.0;
  snap.last_power_w = 0.0;
  snap.duration_s = 2.5;
  const std::string sj = ges::energy_snapshot_json(snap);
  CHECK(sj == "{\"available\":true,\"sample_count\":4,\"energy_j\":168.750,\"avg_power_w\":67.500,\"peak_power_w\":100.000,\"last_power_w\":0.000,\"duration_s\":2.500}");

  // Monotonic timestamp helper.
  const uint64_t t0 = ges::energy_now_us();
  const uint64_t t1 = ges::energy_now_us();
  CHECK(t1 >= t0);
  CHECK(t1 > 0);
}

// ---------------------------------------------------------------------------
// NvmlMonitor: negative paths (always run)
// ---------------------------------------------------------------------------

static void test_nvml_negative() {
  // --- fresh monitor: closed, no error, sample fails cleanly ---
  {
    ges::NvmlMonitor monitor;
    CHECK(!monitor.available());
    CHECK(monitor.device_index() == -1);
    CHECK(monitor.error().empty());
    CHECK(monitor.device_name().empty());
    CHECK(monitor.dll_path().empty());
    CHECK(monitor.driver_version().empty());
    CHECK(monitor.nvml_version().empty());
    CHECK(!monitor.has_total_energy());
    CHECK(monitor.total_energy_error().empty());

    ges::EnergySample sample;
    sample.power_w = 42.0;  // must be wiped by sample()
    CHECK(!monitor.sample(sample));
    CHECK(!sample.ok);
    CHECK(!sample.error.empty());
    CHECK(sample.timestamp_us > 0);
    CHECK_NEAR(sample.power_w, 0.0, 1e-12);
    CHECK_NEAR(sample.temp_c, 0.0, 1e-12);
    CHECK(!monitor.available());
    CHECK(!monitor.error().empty());
    CHECK(contains(sample.error, "not open") || contains(sample.error, "Windows"));

    monitor.close();  // idempotent
    monitor.close();
    CHECK(!monitor.available());
    CHECK(monitor.error().empty());
  }

  // --- negative device index: rejected before touching NVML ---
  {
    ges::NvmlMonitor monitor;
    CHECK(!monitor.open(-1));
    CHECK(!monitor.available());
    CHECK(monitor.device_index() == -1);
    CHECK(contains(monitor.error(), "invalid NVML device index -1"));
    std::printf("negative open(-1): %s\n", monitor.error().c_str());
  }

  // --- nonexistent device: must fail with a non-empty error ---
  {
    ges::NvmlMonitor monitor;
    CHECK(!monitor.open(99));
    CHECK(!monitor.available());
    CHECK(!monitor.error().empty());
    CHECK(monitor.device_index() == -1);
    CHECK(monitor.device_name().empty());
    std::printf("negative open(99): %s\n", monitor.error().c_str());

    ges::EnergySample sample;
    CHECK(!monitor.sample(sample));
    CHECK(!sample.ok);
    CHECK(!sample.error.empty());
    CHECK(!monitor.available());

    // Retrying a failed open must still fail cleanly (no stale state/ref leak).
    CHECK(!monitor.open(99));
    CHECK(!monitor.available());
    CHECK(!monitor.error().empty());
    monitor.close();
    CHECK(monitor.error().empty());
  }

#ifdef _WIN32
  // --- bad nvml.dll path: explicit static override, no silent fallback ---
  {
    char temp_dir[MAX_PATH] = {};
    const DWORD temp_len = GetTempPathA(MAX_PATH, temp_dir);
    std::string bad_path = (temp_len > 0 && temp_len < MAX_PATH) ? std::string(temp_dir) : std::string();
    if (!bad_path.empty() && bad_path.back() != '\\') bad_path += '\\';
    bad_path += "ges_energy_no_such_dir_7f3c\\missing_nvml_12345.dll";

    ges::NvmlMonitor::set_dll_path_override(bad_path);
    {
      ges::NvmlMonitor monitor;
      const bool opened = monitor.open(0);
      CHECK(!opened);
      CHECK(!monitor.available());
      CHECK(!monitor.error().empty());
      CHECK(contains(monitor.error(), "LoadLibraryW"));
      CHECK(contains(monitor.error(), "missing_nvml_12345.dll"));
      CHECK(contains(monitor.error(), "Win32 error"));
      std::printf("negative bad DLL path (set_dll_path_override): %s\n", monitor.error().c_str());

      ges::EnergySample sample;
      CHECK(!monitor.sample(sample));
      CHECK(!sample.ok);
      CHECK(!sample.error.empty());
    }
    ges::NvmlMonitor::set_dll_path_override("");

    // --- same through the GES_NVML_DLL environment variable ---
    const char* old_env = std::getenv("GES_NVML_DLL");
    const std::string saved_env = old_env != nullptr ? std::string(old_env) : std::string();
    _putenv_s("GES_NVML_DLL", bad_path.c_str());
    {
      ges::NvmlMonitor monitor;
      CHECK(!monitor.open(0));
      CHECK(!monitor.available());
      CHECK(!monitor.error().empty());
      CHECK(contains(monitor.error(), "missing_nvml_12345.dll"));
      CHECK(contains(monitor.error(), "Win32 error"));
      std::printf("negative bad DLL path (GES_NVML_DLL): %s\n", monitor.error().c_str());
    }
    _putenv_s("GES_NVML_DLL", saved_env.c_str());
  }
#else
  // --- non-Windows stub: open always fails with a clear error ---
  {
    ges::NvmlMonitor monitor;
    CHECK(!monitor.open(0));
    CHECK(!monitor.available());
    CHECK(!monitor.error().empty());
    CHECK(contains(monitor.error(), "Windows"));
    std::printf("SKIP: bad DLL path negative test is Windows-only; stub error: %s\n", monitor.error().c_str());
  }
#endif
}

// ---------------------------------------------------------------------------
// NvmlMonitor: live probe (SKIP when NVML is unavailable)
// ---------------------------------------------------------------------------

static void test_nvml_live() {
  ges::NvmlMonitor monitor;
  if (!monitor.open(0)) {
    g_live_skipped = true;
    std::printf("SKIP: live NVML probe skipped (NVML unavailable): %s\n", monitor.error().c_str());
    std::printf("SKIP: live assertions (power > 0, temperature, utilisation, memory, energy) were not run.\n");
    return;
  }

  CHECK(monitor.available());
  CHECK(monitor.error().empty());
  CHECK(monitor.device_index() == 0);
  CHECK(!monitor.device_name().empty());
  CHECK(!monitor.dll_path().empty());
  std::printf("LIVE nvml: device_name=%s device_index=%d\n", monitor.device_name().c_str(), monitor.device_index());
  std::printf("LIVE nvml: dll_path=%s\n", monitor.dll_path().c_str());
  std::printf("LIVE nvml: driver_version=%s nvml_version=%s\n", monitor.driver_version().c_str(), monitor.nvml_version().c_str());

  // On a live NVML the "device 99" failure has to name the bad index.
  {
    ges::NvmlMonitor bad;
    CHECK(!bad.open(99));
    CHECK(!bad.available());
    CHECK(contains(bad.error(), "99"));
    std::printf("negative open(99) [live NVML]: %s\n", bad.error().c_str());
  }

  // --- first live sample ---
  ges::EnergySample first;
  CHECK(monitor.sample(first));
  CHECK(first.ok);
  CHECK(first.error.empty());
  CHECK(monitor.error().empty());
  CHECK(first.timestamp_us > 0);
  CHECK(first.power_w > 0.0);
  CHECK(first.temp_c > 0.0);
  CHECK(first.temp_c < 110.0);
  CHECK(first.sm_util_pct >= 0.0 && first.sm_util_pct <= 100.0);
  CHECK(first.mem_util_pct >= 0.0 && first.mem_util_pct <= 100.0);
  CHECK(first.mem_total_mb > 0.0);
  CHECK(first.mem_used_mb >= 0.0);
  CHECK(first.mem_used_mb <= first.mem_total_mb + 1e-6);
  print_sample("LIVE sample", first);

  if (first.has_total_energy) {
    CHECK(first.total_energy_j >= 0.0);
    CHECK(monitor.has_total_energy());
    CHECK(monitor.total_energy_error().empty());
    std::printf("LIVE total energy: available via nvmlDeviceGetTotalEnergyConsumption, total_energy_j=%.3f\n", first.total_energy_j);
  } else {
    CHECK(!monitor.has_total_energy());
    CHECK(!monitor.total_energy_error().empty());
    std::printf("LIVE total energy: NOT available: %s\n", monitor.total_energy_error().c_str());
    std::printf("SKIP: NVML hardware total-energy counter unavailable; power sampling + trapezoid integration is the primary path.\n");
  }

  // --- two monitors coexist; closing one must not shut NVML down ---
  {
    ges::NvmlMonitor second;
    CHECK(second.open(0));
    CHECK(second.available());
    CHECK(second.error().empty());
    CHECK(!second.device_name().empty());
    CHECK(second.device_name() == monitor.device_name());

    ges::EnergySample a;
    ges::EnergySample b;
    CHECK(monitor.sample(a));
    CHECK(second.sample(b));
    CHECK(a.ok);
    CHECK(b.ok);
    CHECK(a.power_w > 0.0);
    CHECK(b.power_w > 0.0);
    CHECK(b.timestamp_us >= a.timestamp_us);

    second.close();
    CHECK(!second.available());
    CHECK(second.device_name().empty());
    CHECK(second.error().empty());

    // The first monitor's reference keeps NVML initialised.
    ges::EnergySample after;
    CHECK(monitor.sample(after));
    CHECK(after.ok);
    CHECK(after.power_w > 0.0);
    CHECK(monitor.available());
  }

  // --- close, sample-on-closed fails, then reopen: init/shutdown round trip ---
  monitor.close();
  CHECK(!monitor.available());
  CHECK(monitor.error().empty());
  CHECK(monitor.device_index() == -1);
  CHECK(monitor.device_name().empty());
  CHECK(monitor.dll_path().empty());
  CHECK(!monitor.has_total_energy());
  CHECK(monitor.total_energy_error().empty());
  {
    ges::EnergySample closed_sample;
    CHECK(!monitor.sample(closed_sample));
    CHECK(!closed_sample.ok);
    CHECK(!closed_sample.error.empty());
    CHECK(contains(closed_sample.error, "not open"));
  }
  CHECK(monitor.open(0));
  CHECK(monitor.available());
  CHECK(!monitor.device_name().empty());
  CHECK(monitor.error().empty());
  CHECK(monitor.device_index() == 0);

  // --- short live sampling loop through the integrator and accumulator ---
  ges::EnergySample current;
  CHECK(monitor.sample(current));
  CHECK(current.ok);
  print_sample("LIVE sample (reopened)", current);

  ges::EnergyIntegrator live_integ;
  ges::EnergyAccumulator live_acc;
  CHECK(live_integ.add(current.power_w, current.timestamp_us));
  CHECK(live_acc.add(current));

  int loop_samples = 1;
  for (int i = 0; i < 5; ++i) {
    sleep_ms(120);
    ges::EnergySample next;
    const bool ok = monitor.sample(next);
    CHECK(ok);
    if (!ok) {
      std::printf("live sampling loop aborted: %s\n", monitor.error().c_str());
      break;
    }
    CHECK(next.ok);
    CHECK(next.error.empty());
    CHECK(next.timestamp_us >= current.timestamp_us);
    CHECK(next.power_w > 0.0);
    CHECK(next.temp_c > 0.0 && next.temp_c < 110.0);
    CHECK(next.sm_util_pct >= 0.0 && next.sm_util_pct <= 100.0);
    CHECK(next.mem_util_pct >= 0.0 && next.mem_util_pct <= 100.0);
    CHECK(next.mem_total_mb > 0.0);
    CHECK(next.mem_used_mb >= 0.0 && next.mem_used_mb <= next.mem_total_mb + 1e-6);
    if (next.has_total_energy && current.has_total_energy) {
      CHECK(next.total_energy_j >= current.total_energy_j - 1e-9);
    }
    CHECK(live_integ.add(next.power_w, next.timestamp_us));
    CHECK(live_acc.add(next));
    current = next;
    ++loop_samples;
  }

  const ges::GesEnergySnapshot snapshot = live_acc.snapshot();
  std::printf("LIVE integrator: samples=%llu energy_j=%.4f last_power_w=%.3f energy_j_held_at_last=%.4f rejected=%llu\n",
              static_cast<unsigned long long>(live_integ.sample_count()), live_integ.energy_j(),
              live_integ.last_power_w(), live_integ.energy_j_held_at(live_integ.last_timestamp_us()),
              static_cast<unsigned long long>(live_integ.rejected_count()));
  std::printf("LIVE snapshot: available=%d sample_count=%llu energy_j=%.4f avg_power_w=%.3f peak_power_w=%.3f last_power_w=%.3f duration_s=%.3f\n",
              snapshot.available ? 1 : 0, static_cast<unsigned long long>(snapshot.sample_count),
              snapshot.energy_j, snapshot.avg_power_w, snapshot.peak_power_w,
              snapshot.last_power_w, snapshot.duration_s);
  print_sample("LIVE last sample", current);
  std::printf("LIVE snapshot json: %s\n", ges::energy_snapshot_json(snapshot).c_str());
  std::printf("LIVE sample json: %s\n", ges::energy_sample_json(current).c_str());

  CHECK(snapshot.available);
  CHECK(snapshot.sample_count == live_integ.sample_count());
  CHECK(snapshot.sample_count == static_cast<uint64_t>(loop_samples));
  CHECK(snapshot.sample_count >= 2);
  CHECK_NEAR(snapshot.energy_j, live_integ.energy_j(), 1e-9);
  CHECK(snapshot.energy_j > 0.0);
  CHECK(snapshot.duration_s > 0.0);
  CHECK(snapshot.peak_power_w > 0.0);
  CHECK(snapshot.avg_power_w > 0.0);
  CHECK(snapshot.last_power_w == current.power_w);
  CHECK_NEAR(snapshot.duration_s,
             static_cast<double>(live_integ.last_timestamp_us() - live_integ.first_timestamp_us()) * 1e-6,
             1e-9);
  CHECK(live_acc.integrator().rejected_count() == 0);
  CHECK_NEAR(live_integ.energy_j_held_at(live_integ.last_timestamp_us()), live_integ.energy_j(), 1e-9);
  CHECK_NEAR(live_integ.energy_j_held_at(live_integ.last_timestamp_us() + 1'000'000),
             live_integ.energy_j() + live_integ.last_power_w(), 1e-6);
  monitor.close();
  CHECK(!monitor.available());
}

int main() {
  std::printf("== ges::EnergyIntegrator / EnergyAccumulator (pure logic) ==\n");
  test_integrator_basics();
  test_integrator_irregular_and_errors();
  test_accumulator();
  test_json();

  std::printf("== ges::NvmlMonitor (negative paths) ==\n");
  test_nvml_negative();

  std::printf("== ges::NvmlMonitor (live probe, SKIP if unavailable) ==\n");
  test_nvml_live();

  std::printf("test_ges_energy: %d checks, %d passed, %d failed\n", g_checks, g_checks - g_fails, g_fails);
  if (g_live_skipped) {
    std::printf("RESULT: %s with SKIP (live NVML unavailable)\n", g_fails == 0 ? "PASS" : "FAIL");
  } else {
    std::printf("RESULT: %s\n", g_fails == 0 ? "PASS" : "FAIL");
  }
  return g_fails == 0 ? 0 : 1;
}
