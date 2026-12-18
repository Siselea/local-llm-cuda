#include "engine/webui_select.h"

#include <cstdio>

namespace engine::webui {
namespace {

std::string read_file(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return {};
  std::string out;
  char buf[1 << 16];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  std::fclose(f);
  return out;
}

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/' || dir.back() == '\\') return dir + name;
  return dir + "\\" + name;
}

}  // namespace

Result select_ui(const std::string& requested_mode, const std::string& override_file,
                 const std::vector<std::string>& search_dirs) {
  Result r;
  const std::string mode = requested_mode.empty() ? std::string("ours") : requested_mode;
  if (mode != "ours" && mode != "llama" && mode != "builtin") {
    r.error = "unknown --webui '" + mode +
              "': expected ours | llama | builtin.  (ours = webui/app.html, llama = "
              "webui/index.html, builtin = minimal page compiled into engine.exe)";
    return r;
  }

  if (mode == "builtin") {
    r.ok = true;
    r.selection.label = "built-in minimal";
    return r;
  }

  // ENGINE_WEBUI_FILE overrides the file for ours/llama (tests, custom builds).
  // An unreadable explicit override is an error: silently falling back would make
  // a typo look like a successful startup with a different UI.
  if (!override_file.empty()) {
    std::string html = read_file(override_file);
    if (html.empty()) {
      r.error = "ENGINE_WEBUI_FILE '" + override_file +
                "' is not readable (missing, a directory, or an empty file).\n"
                "Fix or unset ENGINE_WEBUI_FILE, or pass --webui builtin to use the "
                "embedded minimal page explicitly.";
      return r;
    }
    r.ok = true;
    r.selection.html = std::move(html);
    r.selection.label = "custom file (ENGINE_WEBUI_FILE)";
    r.selection.file = override_file;
    return r;
  }

  const bool ours = mode == "ours";
  const std::string file_name = ours ? "app.html" : "index.html";
  std::string tried;
  for (const std::string& dir : search_dirs) {
    const std::string path = join_path(dir, file_name);
    std::string html = read_file(path);
    tried += "\n  - " + path;
    if (!html.empty()) {
      r.ok = true;
      r.selection.html = std::move(html);
      r.selection.label = ours ? "app.html (ours)" : "index.html (llama.cpp)";
      r.selection.file = path;
      return r;
    }
  }

  r.error = "webui/" + file_name + " not found (--webui " + mode + "); refusing to serve a "
            "different UI.\nTried:" + tried + "\n";
  if (ours)
    r.error += "Restore the webui/ directory from the release/source archive (or run the "
               "engine from the repository root), or pass --webui builtin to use the "
               "embedded minimal page explicitly.";
  else
    r.error += "webui/index.html is the official llama.cpp UI (MIT) shipped with this "
               "version; restore the webui/ directory from the archive, or run "
               "`python tools/fetch_webui.py` (saves build/webui/index.html), or pass "
               "--webui builtin explicitly.";
  return r;
}

std::string describe(const Selection& selection) {
  std::string out = selection.label;
  if (!selection.file.empty())
    out += " [" + selection.file + ", " + std::to_string(selection.html.size()) + " bytes]";
  return out;
}

}  // namespace engine::webui
