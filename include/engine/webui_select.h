#pragma once
// Chat UI selection for `engine serve /`.
//
// The selection is pure filesystem + string logic so it can be unit tested
// without a GPU, a model or a listening socket (tests/test_webui_select.cpp).
//
// Modes (--webui / ENGINE_WEBUI):
//   ours    (default)  webui/app.html          our own offline chat UI
//   llama              webui/index.html        official llama.cpp single-file UI (MIT)
//   builtin            (no file)               minimal page compiled into engine.exe
//
// ENGINE_WEBUI_FILE=<path> overrides the file for ours/llama (tests, custom builds).
//
// A selected file that is missing or unreadable is a startup ERROR.  There is no
// silent fallback to the built-in page: an operator who typed `--webui ours` must
// not silently get a different UI.  `--webui builtin` is the explicit choice for
// the embedded page.  Builtin never touches the filesystem.
#include <string>
#include <vector>

namespace engine::webui {

struct Selection {
  std::string html;   // empty only for the builtin mode
  std::string label;  // e.g. "app.html (ours)", "index.html (llama.cpp)", "built-in minimal"
  std::string file;   // resolved path (empty for builtin)
};

struct Result {
  bool ok = false;
  Selection selection;
  std::string error;  // non-empty iff !ok, a complete user-facing message
};

// `search_dirs` are the webui roots in priority order (for example
// "<exe-dir>/webui", "<exe-dir>/../webui", "webui").  Each directory is tried
// with the file name of the selected mode.
Result select_ui(const std::string& mode, const std::string& override_file,
                 const std::vector<std::string>& search_dirs);

// One-line description for the startup log: label plus "[file, N bytes]".
std::string describe(const Selection& selection);

}  // namespace engine::webui
