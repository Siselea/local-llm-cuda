// GES — GPU Energy Super: energy monitor implementation.
//
// Windows x64 loads nvml.dll dynamically; all other platforms compile a stub.
#include "engine/ges_energy.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ges {

namespace {

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

std::string json_double(double value) {
  if (!std::isfinite(value)) return "null";
  char buffer[512];
  const int written = std::snprintf(buffer, sizeof(buffer), "%.3f", value);
  if (written <= 0) return "null";
  return std::string(buffer);
}

void json_append_string(std::string& out, const std::string& text) {
  out += '"';
  for (const char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char escaped[7];
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned int>(c));
          out += escaped;
        } else {
          out += ch;
        }
    }
  }
  out += '"';
}

}  // namespace

uint64_t energy_now_us() {
  using namespace std::chrono;
  return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

// ---------------------------------------------------------------------------
// EnergyIntegrator
// ---------------------------------------------------------------------------

bool EnergyIntegrator::add(double power_w, uint64_t timestamp_us) {
  if (!std::isfinite(power_w) || power_w < 0.0) {
    ++rejected_count_;
    return false;
  }
  if (has_last_ && timestamp_us < last_ts_us_) {
    ++rejected_count_;
    return false;
  }
  if (!has_last_) {
    // First accepted sample: baseline only, no elapsed interval to integrate.
    has_last_ = true;
    first_ts_us_ = timestamp_us;
    last_ts_us_ = timestamp_us;
    last_power_w_ = power_w;
    ++sample_count_;
    return true;
  }
  double next_energy = energy_j_;
  if (timestamp_us != last_ts_us_) {
    const double dt_s = static_cast<double>(timestamp_us - last_ts_us_) * 1e-6;
    const double delta = 0.5 * (last_power_w_ + power_w) * dt_s;
    if (!std::isfinite(delta)) {
      ++rejected_count_;
      return false;
    }
    next_energy = energy_j_ + delta;
    if (!std::isfinite(next_energy)) {
      ++rejected_count_;
      return false;
    }
  }
  energy_j_ = next_energy;
  last_power_w_ = power_w;
  last_ts_us_ = timestamp_us;
  ++sample_count_;
  return true;
}

double EnergyIntegrator::energy_j() const { return energy_j_; }
double EnergyIntegrator::last_power_w() const { return last_power_w_; }
uint64_t EnergyIntegrator::sample_count() const { return sample_count_; }
uint64_t EnergyIntegrator::rejected_count() const { return rejected_count_; }
bool EnergyIntegrator::has_last() const { return has_last_; }
uint64_t EnergyIntegrator::first_timestamp_us() const { return first_ts_us_; }
uint64_t EnergyIntegrator::last_timestamp_us() const { return last_ts_us_; }

double EnergyIntegrator::energy_j_held_at(uint64_t timestamp_us) const {
  if (!has_last_ || timestamp_us <= last_ts_us_) return energy_j_;
  const double dt_s = static_cast<double>(timestamp_us - last_ts_us_) * 1e-6;
  return energy_j_ + last_power_w_ * dt_s;
}

void EnergyIntegrator::reset() {
  has_last_ = false;
  first_ts_us_ = 0;
  last_ts_us_ = 0;
  last_power_w_ = 0.0;
  energy_j_ = 0.0;
  sample_count_ = 0;
  rejected_count_ = 0;
}

// ---------------------------------------------------------------------------
// EnergyAccumulator
// ---------------------------------------------------------------------------

bool EnergyAccumulator::add(const EnergySample& sample) {
  if (!sample.ok) return false;
  return add(sample.power_w, sample.timestamp_us);
}

bool EnergyAccumulator::add(double power_w, uint64_t timestamp_us) {
  if (!integrator_.add(power_w, timestamp_us)) return false;
  if (integrator_.sample_count() == 1 || power_w > peak_power_w_) peak_power_w_ = power_w;
  power_sum_w_ += power_w;
  return true;
}

void EnergyAccumulator::reset() {
  integrator_.reset();
  peak_power_w_ = 0.0;
  power_sum_w_ = 0.0;
}

const GesEnergySnapshot& EnergyAccumulator::snapshot() const {
  GesEnergySnapshot result;
  result.sample_count = integrator_.sample_count();
  result.available = result.sample_count > 0;
  result.energy_j = integrator_.energy_j();
  result.peak_power_w = peak_power_w_;
  result.last_power_w = integrator_.last_power_w();
  if (result.sample_count > 0) {
    result.duration_s = static_cast<double>(integrator_.last_timestamp_us() - integrator_.first_timestamp_us()) * 1e-6;
    if (result.duration_s > 0.0) {
      result.avg_power_w = result.energy_j / result.duration_s;
    } else {
      // Zero elapsed time: the time-weighted mean is undefined, fall back to
      // the arithmetic mean so a single sample reports its own power.
      result.avg_power_w = power_sum_w_ / static_cast<double>(result.sample_count);
    }
  }
  snapshot_ = result;
  return snapshot_;
}

const EnergyIntegrator& EnergyAccumulator::integrator() const { return integrator_; }

// ---------------------------------------------------------------------------
// JSON formatting
// ---------------------------------------------------------------------------

std::string energy_sample_json(const EnergySample& sample) {
  std::string out;
  out.reserve(320);
  out += "{\"ok\":";
  out += sample.ok ? "true" : "false";
  out += ",\"timestamp_us\":";
  out += std::to_string(static_cast<unsigned long long>(sample.timestamp_us));
  out += ",\"power_w\":";
  out += json_double(sample.power_w);
  out += ",\"temp_c\":";
  out += json_double(sample.temp_c);
  out += ",\"sm_util_pct\":";
  out += json_double(sample.sm_util_pct);
  out += ",\"mem_util_pct\":";
  out += json_double(sample.mem_util_pct);
  out += ",\"mem_used_mb\":";
  out += json_double(sample.mem_used_mb);
  out += ",\"mem_total_mb\":";
  out += json_double(sample.mem_total_mb);
  out += ",\"total_energy_j\":";
  out += json_double(sample.total_energy_j);
  out += ",\"has_total_energy\":";
  out += sample.has_total_energy ? "true" : "false";
  out += ",\"error\":";
  json_append_string(out, sample.error);
  out += '}';
  return out;
}

std::string energy_snapshot_json(const GesEnergySnapshot& snapshot) {
  std::string out;
  out.reserve(256);
  out += "{\"available\":";
  out += snapshot.available ? "true" : "false";
  out += ",\"sample_count\":";
  out += std::to_string(static_cast<unsigned long long>(snapshot.sample_count));
  out += ",\"energy_j\":";
  out += json_double(snapshot.energy_j);
  out += ",\"avg_power_w\":";
  out += json_double(snapshot.avg_power_w);
  out += ",\"peak_power_w\":";
  out += json_double(snapshot.peak_power_w);
  out += ",\"last_power_w\":";
  out += json_double(snapshot.last_power_w);
  out += ",\"duration_s\":";
  out += json_double(snapshot.duration_s);
  out += '}';
  return out;
}

// ---------------------------------------------------------------------------
// NVML ABI (hand-declared; nvml.h is intentionally not included)
// ---------------------------------------------------------------------------

namespace {

// nvmlDevice_t and nvmlUtilization_t / nvmlMemory_t equivalents.  Only the
// fields used here are declared, in the same order as nvml.h.
using NvmlDevice = void*;

struct NvmlUtilization {
  unsigned int gpu;
  unsigned int memory;
};

struct NvmlMemory {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

struct NvmlApi {
  int (*init)() = nullptr;
  int (*shutdown)() = nullptr;
  int (*device_count)(unsigned int*) = nullptr;
  int (*device_handle)(unsigned int, NvmlDevice*) = nullptr;
  int (*device_name)(NvmlDevice, char*, unsigned int) = nullptr;
  int (*device_power)(NvmlDevice, unsigned int*) = nullptr;
  int (*device_temperature)(NvmlDevice, int, unsigned int*) = nullptr;
  int (*device_utilization)(NvmlDevice, NvmlUtilization*) = nullptr;
  int (*device_memory)(NvmlDevice, NvmlMemory*) = nullptr;
  int (*device_total_energy)(NvmlDevice, unsigned long long*) = nullptr;
  const char* (*error_string)(int) = nullptr;
  int (*driver_version)(char*, unsigned int) = nullptr;
  int (*nvml_version)(char*, unsigned int) = nullptr;
};

}  // namespace

#ifdef _WIN32

namespace {

constexpr int kNvmlSuccess = 0;
constexpr int kNvmlTemperatureGpu = 0;

const char* nvml_error_name(int code) noexcept {
  switch (code) {
    case 0: return "NVML_SUCCESS";
    case 1: return "NVML_ERROR_UNINITIALIZED";
    case 2: return "NVML_ERROR_INVALID_ARGUMENT";
    case 3: return "NVML_ERROR_NOT_SUPPORTED";
    case 4: return "NVML_ERROR_NO_PERMISSION";
    case 5: return "NVML_ERROR_ALREADY_INITIALIZED";
    case 6: return "NVML_ERROR_NOT_FOUND";
    case 7: return "NVML_ERROR_INSUFFICIENT_SIZE";
    case 8: return "NVML_ERROR_INSUFFICIENT_POWER";
    case 9: return "NVML_ERROR_DRIVER_NOT_LOADED";
    case 10: return "NVML_ERROR_TIMEOUT";
    case 11: return "NVML_ERROR_IRQ_ISSUE";
    case 12: return "NVML_ERROR_LIBRARY_NOT_FOUND";
    case 13: return "NVML_ERROR_FUNCTION_NOT_FOUND";
    case 14: return "NVML_ERROR_CORRUPTED_INFOROM";
    case 15: return "NVML_ERROR_GPU_IS_LOST";
    case 16: return "NVML_ERROR_RESET_REQUIRED";
    case 17: return "NVML_ERROR_OPERATING_SYSTEM";
    case 18: return "NVML_ERROR_LIB_RM_VERSION_MISMATCH";
    case 19: return "NVML_ERROR_IN_USE";
    case 20: return "NVML_ERROR_MEMORY";
    case 21: return "NVML_ERROR_NO_DATA";
    case 22: return "NVML_ERROR_VGPU_ECC_CONFIGURATION_NOT_SUPPORTED";
    case 23: return "NVML_ERROR_INSUFFICIENT_RESOURCES";
    case 24: return "NVML_ERROR_FREQ_NOT_SUPPORTED";
    case 25: return "NVML_ERROR_ARGUMENT_VERSION_MISMATCH";
    case 26: return "NVML_ERROR_DEPRECATED";
    case 27: return "NVML_ERROR_NOT_READY";
    case 28: return "NVML_ERROR_GPU_NOT_FOUND";
    case 29: return "NVML_ERROR_INVALID_STATE";
    case 999: return "NVML_ERROR_UNKNOWN";
    default: return "NVML_ERROR_UNRECOGNIZED";
  }
}

std::string nvml_result_text(const NvmlApi& api, int code) {
  std::string out = nvml_error_name(code);
  out += " (";
  out += std::to_string(code);
  out += ")";
  if (api.error_string != nullptr) {
    const char* text = api.error_string(code);
    if (text != nullptr && text[0] != '\0') {
      out += ": ";
      out += text;
    }
  }
  return out;
}

const char* win32_error_name(DWORD code) noexcept {
  switch (code) {
    case ERROR_FILE_NOT_FOUND: return "ERROR_FILE_NOT_FOUND";
    case ERROR_PATH_NOT_FOUND: return "ERROR_PATH_NOT_FOUND";
    case ERROR_ACCESS_DENIED: return "ERROR_ACCESS_DENIED";
    case ERROR_INVALID_NAME: return "ERROR_INVALID_NAME";
    case ERROR_ENVVAR_NOT_FOUND: return "ERROR_ENVVAR_NOT_FOUND";
    case ERROR_MOD_NOT_FOUND: return "ERROR_MOD_NOT_FOUND";
    case ERROR_PROC_NOT_FOUND: return "ERROR_PROC_NOT_FOUND";
    case ERROR_BAD_EXE_FORMAT: return "ERROR_BAD_EXE_FORMAT";
    default: return nullptr;
  }
}

std::string win32_error_text(DWORD code) {
  std::string out = "Win32 error " + std::to_string(static_cast<unsigned long>(code));
  const char* name = win32_error_name(code);
  if (name != nullptr) {
    out += " (";
    out += name;
    out += ")";
  }
  return out;
}

std::string wide_to_utf8(const std::wstring& text) {
  if (text.empty()) return std::string();
  const int needed = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
  if (needed <= 0) return std::string();
  std::string out(static_cast<size_t>(needed), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), needed, nullptr, nullptr);
  return out;
}

std::wstring utf8_to_wide(const std::string& text) {
  if (text.empty()) return std::wstring();
  UINT code_page = CP_UTF8;
  int needed = MultiByteToWideChar(code_page, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  if (needed <= 0) {
    code_page = CP_ACP;  // not valid UTF-8: fall back to the ANSI code page
    needed = MultiByteToWideChar(code_page, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  }
  if (needed <= 0) return std::wstring();
  std::wstring out(static_cast<size_t>(needed), L'\0');
  MultiByteToWideChar(code_page, 0, text.data(), static_cast<int>(text.size()), out.data(), needed);
  return out;
}

std::string get_env_utf8(const wchar_t* name) {
  const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
  if (needed == 0) return std::string();
  std::wstring buffer(static_cast<size_t>(needed), L'\0');
  const DWORD got = GetEnvironmentVariableW(name, buffer.data(), needed);
  if (got == 0 || got >= needed) return std::string();
  buffer.resize(got);
  return wide_to_utf8(buffer);
}

std::string trim_copy(const std::string& text) {
  size_t begin = 0;
  size_t end = text.size();
  while (begin < end && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r' || text[begin] == '\n' || text[begin] == '"')) {
    ++begin;
  }
  while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n' || text[end - 1] == '"')) {
    --end;
  }
  return text.substr(begin, end - begin);
}

template <typename Fn>
Fn load_proc(HMODULE module, const char* name) noexcept {
  return reinterpret_cast<Fn>(GetProcAddress(module, name));
}

template <typename Fn>
Fn load_proc_alt(HMODULE module, const char* preferred, const char* fallback) noexcept {
  Fn fn = load_proc<Fn>(module, preferred);
  if (fn == nullptr) fn = load_proc<Fn>(module, fallback);
  return fn;
}

std::vector<std::wstring> build_candidates(const std::string& override_path) {
  std::vector<std::wstring> candidates;
  std::string custom = trim_copy(override_path);
  if (custom.empty()) custom = trim_copy(get_env_utf8(L"GES_NVML_DLL"));
  if (!custom.empty()) {
    // An explicit override is authoritative: do not silently fall back to the
    // default locations (a typo must be visible, and tests rely on this).
    std::wstring wide = utf8_to_wide(custom);
    if (!wide.empty()) candidates.push_back(std::move(wide));
    return candidates;
  }
  wchar_t system_dir[MAX_PATH] = {};
  const UINT system_len = GetSystemDirectoryW(system_dir, MAX_PATH);
  if (system_len > 0 && system_len < MAX_PATH) {
    candidates.push_back(std::wstring(system_dir, system_len) + L"\\nvml.dll");
  }
  candidates.push_back(L"nvml.dll");  // Windows search path (app dir, PATH, ...)
  wchar_t program_files[MAX_PATH] = {};
  const DWORD pf_len = GetEnvironmentVariableW(L"ProgramFiles", program_files, MAX_PATH);
  if (pf_len > 0 && pf_len < MAX_PATH) {
    candidates.push_back(std::wstring(program_files, pf_len) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll");
  } else {
    candidates.push_back(L"C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
  }
  return candidates;
}

struct NvmlGlobal {
  std::mutex mu;
  HMODULE module = nullptr;
  int refs = 0;
  NvmlApi api{};
  std::string dll_path;
  std::string dll_override;
};

NvmlGlobal& nvml_global() {
  // Intentionally leaked so that a NvmlMonitor with static storage duration can
  // be destroyed safely after other statics; the OS reclaims the memory.
  static NvmlGlobal* global = new NvmlGlobal();
  return *global;
}

void nvml_release() noexcept;

// Frees the module on scope exit unless released into the global state.
struct ModuleGuard {
  HMODULE module = nullptr;
  ~ModuleGuard() {
    if (module != nullptr) FreeLibrary(module);
  }
  HMODULE release() noexcept {
    HMODULE out = module;
    module = nullptr;
    return out;
  }
};

// Releases the NVML reference on scope exit unless dismissed.
struct NvmlReferenceGuard {
  bool active = false;
  ~NvmlReferenceGuard() {
    if (active) nvml_release();
  }
  void dismiss() noexcept { active = false; }
};

void append_attempt(std::string& attempts, const std::string& text) {
  if (!attempts.empty()) attempts += "; ";
  attempts += text;
}

// Acquires one process-wide NVML reference.  When this is the first reference
// it loads nvml.dll and calls nvmlInit; when a reference already exists the
// already-initialised function table is reused.  Never throws; on failure
// out_error explains what was attempted (including Win32 error codes).
bool nvml_acquire(NvmlApi& out_api, std::string& out_path, std::string& out_error) noexcept {
  try {
    NvmlGlobal& global = nvml_global();
    std::lock_guard<std::mutex> lock(global.mu);
    if (global.refs > 0) {
      const NvmlApi api_copy = global.api;
      std::string path_copy = global.dll_path;
      out_api = api_copy;
      out_path.swap(path_copy);
      out_error.clear();
      ++global.refs;
      return true;
    }

    const std::vector<std::wstring> candidates = build_candidates(global.dll_override);
    if (candidates.empty()) {
      out_error = "NVML unavailable: the DLL path override (set_dll_path_override / GES_NVML_DLL) is empty or not convertible to UTF-16";
      return false;
    }

    std::string attempts;
    for (const std::wstring& candidate : candidates) {
      const std::string shown = wide_to_utf8(candidate);
      ModuleGuard module;
      module.module = LoadLibraryW(candidate.c_str());
      if (module.module == nullptr) {
        const DWORD code = GetLastError();
        append_attempt(attempts, "LoadLibraryW(\"" + shown + "\") failed: " + win32_error_text(code));
        continue;
      }

      const HMODULE handle = module.module;
      NvmlApi api;
      api.init = load_proc_alt<decltype(api.init)>(handle, "nvmlInit_v2", "nvmlInit");
      api.shutdown = load_proc<decltype(api.shutdown)>(handle, "nvmlShutdown");
      api.device_count = load_proc_alt<decltype(api.device_count)>(handle, "nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
      api.device_handle = load_proc_alt<decltype(api.device_handle)>(handle, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
      api.device_name = load_proc<decltype(api.device_name)>(handle, "nvmlDeviceGetName");
      api.device_power = load_proc<decltype(api.device_power)>(handle, "nvmlDeviceGetPowerUsage");
      api.device_temperature = load_proc<decltype(api.device_temperature)>(handle, "nvmlDeviceGetTemperature");
      api.device_utilization = load_proc<decltype(api.device_utilization)>(handle, "nvmlDeviceGetUtilizationRates");
      api.device_memory = load_proc<decltype(api.device_memory)>(handle, "nvmlDeviceGetMemoryInfo");
      api.device_total_energy = load_proc<decltype(api.device_total_energy)>(handle, "nvmlDeviceGetTotalEnergyConsumption");
      api.error_string = load_proc<decltype(api.error_string)>(handle, "nvmlErrorString");
      api.driver_version = load_proc<decltype(api.driver_version)>(handle, "nvmlSystemGetDriverVersion");
      api.nvml_version = load_proc<decltype(api.nvml_version)>(handle, "nvmlSystemGetNVMLVersion");

      const char* missing = nullptr;
      if (api.init == nullptr) missing = "nvmlInit_v2 / nvmlInit";
      else if (api.shutdown == nullptr) missing = "nvmlShutdown";
      else if (api.device_handle == nullptr) missing = "nvmlDeviceGetHandleByIndex_v2 / nvmlDeviceGetHandleByIndex";
      else if (api.device_name == nullptr) missing = "nvmlDeviceGetName";
      else if (api.device_power == nullptr) missing = "nvmlDeviceGetPowerUsage";
      else if (api.device_temperature == nullptr) missing = "nvmlDeviceGetTemperature";
      else if (api.device_utilization == nullptr) missing = "nvmlDeviceGetUtilizationRates";
      else if (api.device_memory == nullptr) missing = "nvmlDeviceGetMemoryInfo";

      if (missing != nullptr) {
        // GetProcAddress reports a missing export as ERROR_PROC_NOT_FOUND.
        append_attempt(attempts, "GetProcAddress(\"" + std::string(missing) + "\") failed in \"" + shown + "\": " + win32_error_text(ERROR_PROC_NOT_FOUND));
        continue;
      }

      const int init_code = api.init();
      if (init_code != kNvmlSuccess) {
        append_attempt(attempts, "nvmlInit in \"" + shown + "\" failed: " + nvml_result_text(api, init_code));
        continue;
      }

      // nvmlInit succeeded.  From here every failure must call nvmlShutdown
      // before the module guard frees the DLL.
      try {
        std::string path_copy = shown;
        out_api = api;
        out_path = shown;  // may throw
        out_error.clear();
        global.module = module.release();
        global.api = api;
        global.dll_path.swap(path_copy);
        global.refs = 1;
        return true;
      } catch (...) {
        api.shutdown();
        throw;
      }
    }

    if (attempts.empty()) {
      out_error = "NVML unavailable: no nvml.dll candidate path could be built";
    } else {
      out_error = "NVML unavailable: " + attempts;
    }
    return false;
  } catch (...) {
    try {
      out_error = "NVML unavailable: out of memory or unexpected exception while loading nvml.dll";
    } catch (...) {
    }
    return false;
  }
}

// Releases one reference; the last one calls nvmlShutdown and unloads the DLL.
void nvml_release() noexcept {
  try {
    NvmlGlobal& global = nvml_global();
    std::lock_guard<std::mutex> lock(global.mu);
    if (global.refs <= 0) return;
    --global.refs;
    if (global.refs > 0) return;
    if (global.api.shutdown != nullptr) global.api.shutdown();
    if (global.module != nullptr) FreeLibrary(global.module);
    global.module = nullptr;
    global.api = NvmlApi{};
    global.dll_path.clear();
  } catch (...) {
  }
}

}  // namespace

#endif  // _WIN32

// ---------------------------------------------------------------------------
// NvmlMonitor
// ---------------------------------------------------------------------------

struct NvmlMonitor::Impl {
  bool bound = false;
  bool holds_reference = false;
  int device_index = -1;
  NvmlApi api{};
  NvmlDevice device = nullptr;
  std::string device_name;
  std::string driver_version;
  std::string nvml_version;
  std::string dll_path;
  std::string error;
  std::string total_energy_error;
  bool has_total_energy = false;

  void close_impl() noexcept;
  bool open_impl(int index) noexcept;
  bool sample_impl(EnergySample& out) noexcept;
};

NvmlMonitor::NvmlMonitor() : impl_(new Impl()) {}

NvmlMonitor::~NvmlMonitor() {
  if (impl_) impl_->close_impl();
}

void NvmlMonitor::Impl::close_impl() noexcept {
  if (holds_reference) {
#ifdef _WIN32
    nvml_release();
#endif
    holds_reference = false;
  }
  bound = false;
  device = nullptr;
  device_index = -1;
  api = NvmlApi{};
  device_name.clear();
  driver_version.clear();
  nvml_version.clear();
  dll_path.clear();
  error.clear();
  total_energy_error.clear();
  has_total_energy = false;
}

bool NvmlMonitor::Impl::open_impl(int index) noexcept {
  close_impl();
  try {
    if (index < 0) {
      error = "invalid NVML device index " + std::to_string(index) + " (must be >= 0)";
      return false;
    }
#ifdef _WIN32
    NvmlApi loaded;
    std::string loaded_path;
    std::string load_error;
    if (!nvml_acquire(loaded, loaded_path, load_error)) {
      error = load_error.empty() ? std::string("NVML is not available") : load_error;
      return false;
    }
    NvmlReferenceGuard guard;
    guard.active = true;

    if (loaded.device_count != nullptr) {
      unsigned int count = 0;
      if (loaded.device_count(&count) == kNvmlSuccess && static_cast<unsigned int>(index) >= count) {
        error = "NVML device index " + std::to_string(index) + " is out of range (NVML reports " + std::to_string(count) + " device(s))";
        return false;
      }
    }

    NvmlDevice device_handle = nullptr;
    int code = loaded.device_handle(static_cast<unsigned int>(index), &device_handle);
    if (code != kNvmlSuccess || device_handle == nullptr) {
      error = "nvmlDeviceGetHandleByIndex(" + std::to_string(index) + ") failed: " + nvml_result_text(loaded, code);
      return false;
    }

    char name_buffer[128] = {};
    code = loaded.device_name(device_handle, name_buffer, static_cast<unsigned int>(sizeof(name_buffer)));
    if (code != kNvmlSuccess) {
      error = "nvmlDeviceGetName failed: " + nvml_result_text(loaded, code);
      return false;
    }
    name_buffer[sizeof(name_buffer) - 1] = '\0';
    std::string name_text(name_buffer);

    char version_buffer[96] = {};
    std::string driver_text;
    if (loaded.driver_version != nullptr) {
      version_buffer[0] = '\0';
      if (loaded.driver_version(version_buffer, static_cast<unsigned int>(sizeof(version_buffer))) == kNvmlSuccess) {
        version_buffer[sizeof(version_buffer) - 1] = '\0';
        driver_text = version_buffer;
      }
    }
    std::string nvml_text;
    if (loaded.nvml_version != nullptr) {
      version_buffer[0] = '\0';
      if (loaded.nvml_version(version_buffer, static_cast<unsigned int>(sizeof(version_buffer))) == kNvmlSuccess) {
        version_buffer[sizeof(version_buffer) - 1] = '\0';
        nvml_text = version_buffer;
      }
    }

    // Commit: only non-throwing operations from here on.
    api = loaded;
    device = device_handle;
    device_index = index;
    device_name.swap(name_text);
    driver_version.swap(driver_text);
    nvml_version.swap(nvml_text);
    dll_path.swap(loaded_path);
    error.clear();
    total_energy_error.clear();
    has_total_energy = false;
    bound = true;
    holds_reference = true;
    guard.dismiss();
    return true;
#else
    error = "NVML energy monitoring is only available on Windows (this is the non-Windows stub)";
    return false;
#endif
  } catch (...) {
    try {
      error = "unexpected exception while opening NVML";
    } catch (...) {
    }
    return false;
  }
}

bool NvmlMonitor::Impl::sample_impl(EnergySample& out) noexcept {
  try {
    out = EnergySample{};
    out.timestamp_us = energy_now_us();
    if (!bound || device == nullptr) {
      if (error.empty()) error = "NVML monitor is not open";
      out.error = error;
      return false;
    }

    EnergySample current;
    current.timestamp_us = out.timestamp_us;
#ifdef _WIN32
    const auto fail = [&](const char* call, int code) -> bool {
      current.ok = false;
      current.error = std::string(call) + " failed: " + nvml_result_text(api, code);
      error = current.error;
      out = current;
      return false;
    };

    unsigned int milliwatts = 0;
    int code = api.device_power(device, &milliwatts);
    if (code != kNvmlSuccess) return fail("nvmlDeviceGetPowerUsage", code);
    current.power_w = static_cast<double>(milliwatts) / 1000.0;

    unsigned int temperature = 0;
    code = api.device_temperature(device, kNvmlTemperatureGpu, &temperature);
    if (code != kNvmlSuccess) return fail("nvmlDeviceGetTemperature", code);
    current.temp_c = static_cast<double>(temperature);

    NvmlUtilization utilization = {0, 0};
    code = api.device_utilization(device, &utilization);
    if (code != kNvmlSuccess) return fail("nvmlDeviceGetUtilizationRates", code);
    current.sm_util_pct = static_cast<double>(utilization.gpu);
    current.mem_util_pct = static_cast<double>(utilization.memory);

    NvmlMemory memory = {};
    code = api.device_memory(device, &memory);
    if (code != kNvmlSuccess) return fail("nvmlDeviceGetMemoryInfo", code);
    const double mebibyte = 1024.0 * 1024.0;
    current.mem_used_mb = static_cast<double>(memory.used) / mebibyte;
    current.mem_total_mb = static_cast<double>(memory.total) / mebibyte;

    // Optional: the hardware energy counter.  Never fails the sample.
    if (api.device_total_energy != nullptr) {
      unsigned long long millijoules = 0;
      code = api.device_total_energy(device, &millijoules);
      if (code == kNvmlSuccess) {
        current.has_total_energy = true;
        current.total_energy_j = static_cast<double>(millijoules) / 1000.0;
        has_total_energy = true;
        total_energy_error.clear();
      } else {
        has_total_energy = false;
        total_energy_error = "nvmlDeviceGetTotalEnergyConsumption failed: " + nvml_result_text(api, code);
      }
    } else {
      has_total_energy = false;
      total_energy_error = "nvmlDeviceGetTotalEnergyConsumption is not exported by the loaded nvml.dll";
    }

    current.ok = true;
    current.error.clear();
    error.clear();
    out = std::move(current);
    return true;
#else
    error = "NVML energy monitoring is only available on Windows (this is the non-Windows stub)";
    out.error = error;
    return false;
#endif
  } catch (...) {
    try {
      out.ok = false;
      if (out.error.empty()) out.error = "unexpected exception while sampling NVML";
      error = out.error;
    } catch (...) {
    }
    return false;
  }
}

bool NvmlMonitor::open(int device_index) noexcept {
  return impl_->open_impl(device_index);
}

void NvmlMonitor::close() noexcept {
  impl_->close_impl();
}

bool NvmlMonitor::available() const noexcept {
  return impl_->bound;
}

bool NvmlMonitor::sample(EnergySample& out) noexcept {
  return impl_->sample_impl(out);
}

const std::string& NvmlMonitor::error() const noexcept { return impl_->error; }
const std::string& NvmlMonitor::device_name() const noexcept { return impl_->device_name; }
int NvmlMonitor::device_index() const noexcept { return impl_->device_index; }
const std::string& NvmlMonitor::driver_version() const noexcept { return impl_->driver_version; }
const std::string& NvmlMonitor::nvml_version() const noexcept { return impl_->nvml_version; }
const std::string& NvmlMonitor::dll_path() const noexcept { return impl_->dll_path; }
bool NvmlMonitor::has_total_energy() const noexcept { return impl_->has_total_energy; }
const std::string& NvmlMonitor::total_energy_error() const noexcept { return impl_->total_energy_error; }

void NvmlMonitor::set_dll_path_override(const std::string& path) noexcept {
#ifdef _WIN32
  try {
    NvmlGlobal& global = nvml_global();
    std::lock_guard<std::mutex> lock(global.mu);
    global.dll_override = path;
  } catch (...) {
  }
#else
  (void)path;
#endif
}

}  // namespace ges
