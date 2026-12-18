// test_webui_select.cpp - unit tests for engine::webui::select_ui()
//
// Task 1 (WebUI files vs. release package consistency):
//   * ours/llama resolve the configured file in priority order
//   * a missing/unreadable selected file is an ERROR, never a silent fallback
//     to the built-in page (the bug: --webui llama with no index.html served the
//     minimal page with only a WARN)
//   * an unknown mode is an error (was: WARN + ours)
//   * builtin never touches the filesystem and ignores ENGINE_WEBUI_FILE
//   * ENGINE_WEBUI_FILE overrides ours/llama; unreadable override is an error
//   * the repository ships both UI files (so the release archive must too)
#include "engine/webui_select.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_fail;                                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
    }                                                                          \
  } while (0)

static std::string read_all(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static void write_file(const fs::path& p, const std::string& body) {
  std::ofstream out(p, std::ios::binary);
  out << body;
}

static bool has(const std::string& s, const std::string& needle) {
  return s.find(needle) != std::string::npos;
}

int main() {
  using engine::webui::select_ui;

  const fs::path root = fs::current_path() / "build" / "test_webui_select_tmp";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "dir1", ec);
  if (ec) std::printf("create_directories error: %s\n", ec.message().c_str());
  fs::create_directories(root / "dir2", ec);
  fs::create_directories(root / "empty", ec);
  write_file(root / "dir2" / "app.html", "<html>ours-from-dir2</html>");
  write_file(root / "dir1" / "index.html", "<!doctype html><title>llama</title>");
  write_file(root / "empty" / "app.html", "");
  const std::string dir1 = (root / "dir1").string();
  const std::string dir2 = (root / "dir2").string();
  const std::string empty = (root / "empty").string();

  // 1. ours found in a later search dir (priority order).
  {
    auto r = select_ui("ours", "", {dir1, dir2});
    CHECK(r.ok);
    CHECK(r.error.empty());
    CHECK(r.selection.html == "<html>ours-from-dir2</html>");
    CHECK(r.selection.label == "app.html (ours)");
    CHECK(r.selection.file == (root / "dir2" / "app.html").string());
    CHECK(has(engine::webui::describe(r.selection), "bytes]"));
    CHECK(has(engine::webui::describe(r.selection), "app.html (ours)"));
  }

  // 2. First dir wins when both contain the file.
  {
    write_file(root / "dir1" / "app.html", "<html>ours-from-dir1</html>");
    auto r = select_ui("ours", "", {dir1, dir2});
    CHECK(r.ok);
    CHECK(r.selection.html == "<html>ours-from-dir1</html>");
    CHECK(r.selection.file == (root / "dir1" / "app.html").string());
    fs::remove(root / "dir1" / "app.html", ec);
  }

  // 3. ours missing: ERROR (not a fallback), mentions the tried paths and advice.
  {
    auto r = select_ui("ours", "", {dir1});
    CHECK(!r.ok);
    CHECK(r.selection.html.empty());
    CHECK(has(r.error, "webui/app.html not found"));
    CHECK(has(r.error, "--webui builtin"));
    CHECK(has(r.error, (root / "dir1" / "app.html").string()));
  }

  // 4. llama resolves index.html and never app.html.
  {
    auto r = select_ui("llama", "", {dir1});
    CHECK(r.ok);
    CHECK(r.selection.label == "index.html (llama.cpp)");
    CHECK(has(r.selection.html, "<title>llama</title>"));
  }

  // 5. llama missing: ERROR even though app.html exists in another dir.
  {
    auto r = select_ui("llama", "", {dir2});
    CHECK(!r.ok);
    CHECK(r.selection.html.empty());
    CHECK(has(r.error, "webui/index.html not found"));
    CHECK(has(r.error, "fetch_webui.py"));
  }

  // 6. Empty file is not a usable UI.
  {
    auto r = select_ui("ours", "", {empty});
    CHECK(!r.ok);
    CHECK(has(r.error, "webui/app.html not found"));
  }

  // 7. Unknown mode is an error (was: WARN + ours).
  {
    auto r = select_ui("nonsense", "", {dir1, dir2});
    CHECK(!r.ok);
    CHECK(has(r.error, "unknown --webui 'nonsense'"));
    CHECK(has(r.error, "ours | llama | builtin"));
  }

  // 8. builtin works with no files, ignores the override and the search dirs.
  {
    auto r = select_ui("builtin", (root / "does-not-exist.html").string(), {});
    CHECK(r.ok);
    CHECK(r.selection.html.empty());  // empty => kIndexHtml
    CHECK(r.selection.label == "built-in minimal");
    CHECK(r.selection.file.empty());
    CHECK(engine::webui::describe(r.selection) == "built-in minimal");
  }

  // 9. ENGINE_WEBUI_FILE override for ours/llama.
  {
    const std::string custom = (root / "custom.html").string();
    write_file(custom, "<html>custom</html>");
    auto r = select_ui("ours", custom, {dir1});
    CHECK(r.ok);
    CHECK(r.selection.html == "<html>custom</html>");
    CHECK(r.selection.label == "custom file (ENGINE_WEBUI_FILE)");
    CHECK(r.selection.file == custom);
    auto r2 = select_ui("llama", custom, {});
    CHECK(r2.ok);
    CHECK(r2.selection.html == "<html>custom</html>");
  }

  // 10. Unreadable override is an error, not "ignore and use ours".
  {
    const std::string missing = (root / "nope.html").string();
    auto r = select_ui("ours", missing, {dir2});
    CHECK(!r.ok);
    CHECK(r.selection.html.empty());
    CHECK(has(r.error, "ENGINE_WEBUI_FILE"));
    CHECK(has(r.error, missing));
    CHECK(has(r.error, "--webui builtin"));
  }

  // 11. Empty requested mode means ours (config default).
  {
    auto r = select_ui("", "", {dir2});
    CHECK(r.ok);
    CHECK(r.selection.label == "app.html (ours)");
  }

  // 12. Repository content: both UIs are actually shipped alongside the sources
  //     (the release archive's REQUIRED list is checked by tools/make_source_archive.py).
  {
    const fs::path webui = fs::path("webui");
    if (fs::exists(webui / "app.html")) {
      auto ours = select_ui("ours", "", {webui.string()});
      CHECK(ours.ok);
      CHECK(has(ours.selection.html, "<html"));
      auto llama = select_ui("llama", "", {webui.string()});
      CHECK(llama.ok);
      CHECK(llama.selection.html.size() > 1000000);  // full official single-file UI
      CHECK(has(llama.selection.html, "<html"));
      CHECK(fs::exists(webui / "LICENSE.llama.cpp.txt"));
    } else {
      std::printf("SKIP repo webui check (cwd is not the repository root)\n");
    }
  }

  fs::remove_all(root, ec);
  std::printf("%s (%d checks, %d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
  return g_fail == 0 ? 0 : 1;
}
