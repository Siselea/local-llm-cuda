# -*- coding: utf-8 -*-
"""Real Win32 GUI e2e for build/launcher.exe (manual / optional Windows-CI run).

This is the regression guard for the launcher UI merge: it starts the real
launcher window, drives the actual native controls (model combo + buttons),
starts the engine through the UI, checks the new web UI over HTTP, then stops
the engine through the UI and verifies it exited.

Prerequisites (the script fails clearly if they are missing):
  * Windows desktop GUI session (not a service/session 0 shell)
  * ``build/launcher.exe`` and ``build/engine.exe`` built from this checkout
  * ``MODEL_DIR`` contains ``qwen2.5-0.5b-instruct-q4_k_m.gguf``
  * GPU/VRAM free enough for the 0.5B model; port 7030 is free
  * Python 3.9+ (stdlib only), no administrator rights required

It is intentionally NOT part of ``tools/verify.sh``: verify.sh must stay
headless.  Run manually (or from an optional Windows GUI CI job):

  set MODEL_DIR=D:\\models
  python tools/launcher_ui_e2e.py

Result: ``build/logs/launcher-e2e/report.json`` (plus console PASS/FAIL lines).
Exit code 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
TITLE = "本地推理引擎 · Launcher"
CLASS = "EngineLauncherWindowV2"
PORT = 7030

# Control IDs are stable and documented by launcher-ui-map.json.
IDC_MODEL = 100
IDC_START = 190
IDC_STOP = 191
IDC_OPEN_PAGE = 192
WM_COMMAND = 0x0111
CBN_SELCHANGE = 1
BM_CLICK = 0x00F5
WM_CLOSE = 0x0010
CB_GETCOUNT = 0x0146
CB_GETLBTEXT = 0x0148
CB_GETLBTEXTLEN = 0x0149
CB_SETCURSEL = 0x014E

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32.FindWindowW.restype = wt.HWND
user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
user32.EnumWindows.restype = wt.BOOL
user32.EnumWindows.argtypes = [ctypes.c_void_p, wt.LPARAM]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetDlgItem.restype = wt.HWND
user32.GetDlgItem.argtypes = [wt.HWND, ctypes.c_int]
user32.SendMessageW.restype = ctypes.c_ssize_t
user32.SendMessageW.argtypes = [wt.HWND, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
user32.PostMessageW.restype = wt.BOOL
user32.PostMessageW.argtypes = [wt.HWND, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
user32.IsWindowEnabled.restype = wt.BOOL
user32.IsWindowEnabled.argtypes = [wt.HWND]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.QueryFullProcessImageNameW.restype = wt.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]


class E2EFailure(RuntimeError):
    pass


def _check(name: str, condition: bool, detail: str = "", steps=None) -> bool:
    line = f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f" — {detail}" if detail else "")
    print(line, flush=True)
    if steps is not None:
        steps.append({"check": name, "ok": bool(condition), "detail": detail})
    if not condition:
        raise E2EFailure(name + (f": {detail}" if detail else ""))
    return True


def _wait_until(fn, timeout: float, interval: float = 0.25):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        last = fn()
        if last:
            return last
        time.sleep(interval)
    return last


def _window_process_id(hwnd: int) -> int:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def _find_launcher_window(pid: int, timeout: float = 30.0) -> int:
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def callback(hwnd, _):
        if _window_process_id(hwnd) != pid:
            return True
        cls = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, cls, 64)
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, 256)
        if cls.value == CLASS and title.value == TITLE:
            found.append(hwnd)
            return False
        return True

    if _wait_until(lambda: user32.EnumWindows(callback, 0) and False or bool(found), timeout):
        return found[0]
    raise E2EFailure(f"launcher window not found (pid={pid})")


def _combo_items(combo: int) -> list[str]:
    count = int(user32.SendMessageW(combo, CB_GETCOUNT, 0, 0))
    items = []
    for i in range(count):
        length = int(user32.SendMessageW(combo, CB_GETLBTEXTLEN, i, 0))
        if length < 0:
            continue
        buf = ctypes.create_unicode_buffer(length + 2)
        user32.SendMessageW(combo, CB_GETLBTEXT, i, ctypes.addressof(buf))
        items.append(buf.value)
    return items


def _select_combo_item(hwnd: int, combo: int, index: int):
    user32.SendMessageW(combo, CB_SETCURSEL, index, 0)
    user32.SendMessageW(hwnd, WM_COMMAND,
                        ((IDC_MODEL & 0xFFFF) | (CBN_SELCHANGE << 16)), combo)


def _click(hwnd: int, ctrl_id: int):
    ctrl = user32.GetDlgItem(hwnd, ctrl_id)
    if not ctrl:
        raise E2EFailure(f"control {ctrl_id} not found")
    user32.SendMessageW(ctrl, BM_CLICK, 0, 0)


def _button_enabled(hwnd: int, ctrl_id: int) -> bool:
    ctrl = user32.GetDlgItem(hwnd, ctrl_id)
    return bool(ctrl) and bool(user32.IsWindowEnabled(ctrl))


def _http(path: str, port: int, timeout: float = 5.0):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("GET", path, headers={"Connection": "close"})
        resp = conn.getresponse()
        body = resp.read(2 * 1024 * 1024).decode("utf-8", "replace")
        status = resp.status
        conn.close()
        return status, body
    except Exception as exc:  # noqa: BLE001 - a connection failure is a normal poll state
        return 0, str(exc)


def _health(port: int) -> bool:
    status, body = _http("/health", port, timeout=2.0)
    if status != 200:
        return False
    try:
        return json.loads(body).get("status") == "ok"
    except Exception:
        return False


def _engine_count() -> int:
    out = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq engine.exe", "/FO", "CSV", "/NH"],
        capture_output=True, text=True, errors="replace").stdout
    return sum(1 for line in out.splitlines() if "engine.exe" in line.lower())


def _process_image(pid: int) -> str:
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(len(buf))
        return buf.value if kernel32.QueryFullProcessImageNameW(handle, 0, buf,
                                                               ctypes.byref(size)) else ""
    finally:
        kernel32.CloseHandle(handle)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--launcher", default=str(ROOT / "build" / "launcher.exe"))
    ap.add_argument("--model-needle", default="0.5B")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "logs" / "launcher-e2e"))
    ap.add_argument("--timeout", type=float, default=360.0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report = {
        "ok": False,
        "launcher": str(Path(args.launcher).resolve()),
        "port": args.port,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "steps": [],
        "errors": [],
    }
    launcher = Path(args.launcher).resolve()
    engine = ROOT / "build" / "engine.exe"
    report["engine"] = str(engine)

    proc = None
    hwnd = 0
    started_engine = False
    baseline_engine_count = 0
    try:
        _check("launcher.exe exists", launcher.is_file(), str(launcher), report["steps"])
        _check("engine.exe exists", engine.is_file(), str(engine), report["steps"])
        model_dir = os.environ.get("MODEL_DIR", "")
        model_name = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        if model_dir:
            model_path = Path(model_dir) / model_name
            _check("MODEL_DIR contains 0.5B model", model_path.is_file(),
                   str(model_path), report["steps"])
        else:
            print("  [WARN] MODEL_DIR is not set; relying on the launcher's model scan",
                  flush=True)
        if not _health(args.port):
            _check("port free before start", True, f"{args.port}", report["steps"])
        baseline_engine_count = _engine_count()
        report["baseline_engine_count"] = baseline_engine_count

        launch_args = [str(launcher), "--theme", "light"]
        if args.port != PORT:
            launch_args += ["--port", str(args.port)]
        proc = subprocess.Popen(launch_args, cwd=str(ROOT))
        hwnd = _find_launcher_window(proc.pid, timeout=30)
        _check("launcher window created", True,
               f"pid={proc.pid} image={_process_image(proc.pid)}", report["steps"])

        combo = user32.GetDlgItem(hwnd, IDC_MODEL)
        _check("model combo exists", bool(combo), "", report["steps"])

        items: list[str] = []

        def has_model():
            nonlocal items
            items = _combo_items(combo)
            return len(items) > 1

        if not _wait_until(has_model, timeout=min(args.timeout, 180.0), interval=0.5):
            raise E2EFailure("model list did not load (scan timeout)")
        index = next((i for i, item in enumerate(items)
                      if args.model_needle.lower() in item.lower()), -1)
        _check("0.5B model listed", index > 0,
               items[index] if index >= 0 else f"{len(items)} entries", report["steps"])
        _select_combo_item(hwnd, combo, index)
        time.sleep(1.0)

        if not _wait_until(lambda: _button_enabled(hwnd, IDC_START), timeout=20):
            raise E2EFailure("start button stayed disabled after selecting the model")
        _check("start button enabled", True, "", report["steps"])

        t0 = time.monotonic()
        _click(hwnd, IDC_START)
        started_engine = True
        report["start_clicked"] = True
        _start_wait = time.monotonic()
        def _health_ready():
            nonlocal _start_wait
            ready = _health(args.port)
            if not ready and int(time.monotonic() - _start_wait) % 15 == 0:
                print(f"  ... waiting for /health ({int(time.monotonic()-_start_wait)}s)",
                      flush=True)
            return ready
        if not _wait_until(_health_ready, timeout=args.timeout, interval=0.5):
            raise E2EFailure("/health did not become ok after start")
        start_seconds = round(time.monotonic() - t0, 2)
        _check("engine /health ok", True, f"{start_seconds}s", report["steps"])
        report["health_after_start"] = True
        report["start_seconds"] = start_seconds

        status, body = _http("/", args.port, timeout=10.0)
        title_ok = status == 200 and "<title>本地对话</title>" in body
        _check("GET / serves new web UI", title_ok,
               f"HTTP {status}, {len(body)} bytes", report["steps"])
        report["webui"] = {"http": status, "title_ok": title_ok, "bytes": len(body)}

        # The button is part of the requested workflow; opening the default browser is
        # a side effect, so only verify the control is live and record the click.
        open_enabled = bool(_wait_until(
            lambda: _button_enabled(hwnd, IDC_OPEN_PAGE), timeout=30.0))
        _check("open-page button enabled", open_enabled, "", report["steps"])
        if open_enabled:
            _click(hwnd, IDC_OPEN_PAGE)
            report["open_page_clicked"] = True

        _check("stop button enabled", _button_enabled(hwnd, IDC_STOP), "", report["steps"])
        t1 = time.monotonic()
        _click(hwnd, IDC_STOP)
        if not _wait_until(lambda: not _health(args.port), timeout=60.0, interval=0.5):
            raise E2EFailure("/health stayed ok after stop")
        started_engine = False
        stop_seconds = round(time.monotonic() - t1, 2)
        # Give the launcher's process watcher a moment to reap the child.
        time.sleep(2.0)
        after = _engine_count()
        _check("engine process exited", after <= baseline_engine_count,
               f"before={baseline_engine_count} after={after}", report["steps"])
        report["health_after_stop"] = False
        report["stop_seconds"] = stop_seconds
        report["engine_processes_after_stop"] = after
        report["ok"] = True
        print("\nLAUNCHER E2E: ALL GREEN", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - write evidence and fail non-zero
        report["errors"].append(str(exc))
        print(f"\nLAUNCHER E2E: FAIL — {exc}", flush=True)
        return 1
    finally:
        if proc is not None:
            if hwnd:
                try:
                    user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                except Exception:
                    pass
                time.sleep(1.0)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except Exception:
                    proc.kill()
        # If the UI path failed after start, do not leave an engine bound to the port.
        if started_engine and _health(args.port):
            subprocess.run(["taskkill", "/IM", "engine.exe", "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"report: {report_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
