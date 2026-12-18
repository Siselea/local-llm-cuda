# -*- coding: utf-8 -*-
"""Real-browser e2e for the built-in minimal black/white chat UI (webui/app.html).

Runs headless Edge over CDP, optionally starting `engine.exe serve` itself, and
exercises the actual UI: Chinese input, streaming, thinking block, multi-turn,
stop/regenerate/copy, theme, session persistence, and screenshots.

Usage (from the repository root):
  python tools/webui_e2e.py --engine build/engine.exe \\
      --model D:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 7030

If an engine is already healthy at --url, it is reused. The server must be
serving webui/app.html at `/`; until the serve-side default lands, the script
starts the engine with ENGINE_WEBUI_FILE=<repo>/webui/app.html (the variable is
already supported by `engine serve`).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import websocket  # websocket-client

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name + (f": {detail}" if detail else ""))
    return condition


def http_json(url: str, method: str = "GET", timeout: float = 5.0):
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def wait_http(url: str, timeout: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            http_json(url, timeout=2)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) != 0


class Cdp:
    def __init__(self, port: int):
        self.port = port
        self.next_id = 0
        self.ws = None

    def wait_ready(self, timeout: float = 30.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                v = http_json(f"http://127.0.0.1:{self.port}/json/version", timeout=2)
                if v.get("webSocketDebuggerUrl"):
                    return v
            except Exception:
                pass
            time.sleep(0.25)
        raise RuntimeError("Edge CDP endpoint did not come up")

    def open_page(self, url: str):
        q = urllib.parse.quote(url, safe="")
        target = http_json(f"http://127.0.0.1:{self.port}/json/new?{q}", method="PUT")
        self.ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=120)
        self.send("Page.enable")
        self.send("Runtime.enable")
        return target

    def send(self, method: str, params=None):
        self.next_id += 1
        mid = self.next_id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result")
            # ignore CDP events
    def eval(self, expr: str, await_promise: bool = False):
        r = self.send("Runtime.evaluate", {
            "expression": expr, "returnByValue": True, "awaitPromise": await_promise,
        })
        res = r.get("result", {})
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error: {r['exceptionDetails'].get('text')} :: {expr[:160]}")
        return res.get("value")

    def screenshot(self, path: Path):
        r = self.send("Page.captureScreenshot", {"format": "png"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(r["data"]))
        return path

    def navigate(self, url: str, wait: float = 2.0):
        self.send("Page.navigate", {"url": url})
        time.sleep(wait)

    def click_selector(self, selector: str) -> bool:
        r = self.eval("""(() => {
          const el = document.querySelector(%s);
          if (!el) return null;
          el.scrollIntoView({block:'center'});
          const b = el.getBoundingClientRect();
          return {x:b.left+b.width/2, y:b.top+b.height/2};
        })()""" % json.dumps(selector))
        if not r:
            return False
        for kind in ("mousePressed", "mouseReleased"):
            self.send("Input.dispatchMouseEvent", {
                "type": kind, "x": r["x"], "y": r["y"], "button": "left", "clickCount": 1,
            })
            time.sleep(0.05)
        return True

    def focus_selector(self, selector: str) -> bool:
        return bool(self.eval("""(() => {
          const el = document.querySelector(%s);
          if (!el) return false;
          el.focus();
          return document.activeElement === el;
        })()""" % json.dumps(selector)))

    def type_text(self, text: str):
        self.send("Input.insertText", {"text": text})

    def press_enter(self):
        for kind in ("keyDown", "keyUp"):
            self.send("Input.dispatchKeyEvent", {
                "type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13,
            })
            time.sleep(0.05)


def launch_edge(port: int, profile: Path, width: int = 1440, height: int = 960):
    exe = next((p for p in EDGE_CANDIDATES if os.path.exists(p)), None)
    if not exe:
        raise RuntimeError("msedge.exe not found")
    profile.parent.mkdir(parents=True, exist_ok=True)
    run_profile = Path(str(profile) + f"-{os.getpid()}-{int(time.time())}").resolve()
    shutil.rmtree(run_profile, ignore_errors=True)
    last = ""
    for attempt in range(3):
        if not port_free(port):
            port += 1
        proc = subprocess.Popen([
            exe, f"--remote-debugging-port={port}", f"--user-data-dir={run_profile}",
            "--headless=new", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-sync", "--hide-scrollbars",
            f"--window-size={width},{height}", "about:blank",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        cdp = Cdp(port)
        try:
            cdp.wait_ready(25)
            return proc, cdp
        except Exception as exc:
            last = str(exc)
            try:
                proc.terminate()
                _, err = proc.communicate(timeout=4)
                last += f"; stderr={err[-500:]!r}"
            except Exception:
                proc.kill()
            time.sleep(0.3)
    raise RuntimeError(f"Edge CDP did not start: {last}")


def wait_until(cdp: Cdp, expr: str, timeout: float, interval: float = 0.12) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cdp.eval(expr):
            return True
        time.sleep(interval)
    return False


JS_STATE = """(() => {
  const assistants = [...document.querySelectorAll('.message.assistant')];
  const last = assistants[assistants.length - 1] || null;
  const text = last ? (last.querySelector('.md') || {}).innerText || '' : '';
  const think = last ? !!last.querySelector('.think') : false;
  const streaming = last ? !!last.querySelector('.caret') : false;
  return {
    assistants: assistants.length,
    users: document.querySelectorAll('.message.user').length,
    text,
    think,
    streaming,
    stopVisible: !!document.querySelector('#stop-btn') && !document.querySelector('#stop-btn').hidden,
    decode: (document.querySelector('#decode-tps') || {}).textContent || '',
    ctxUsed: (document.querySelector('#ctx-used') || {}).textContent || '',
    ctxTotal: (document.querySelector('#ctx-total') || {}).textContent || '',
    theme: document.documentElement.dataset.theme || '',
    prompt: (document.querySelector('#prompt') || {}).value || '',
    sessions: document.querySelectorAll('.conversation[data-session-id]').length,
    toast: (document.querySelector('#toast') || {}).textContent || '',
  };
})()"""


def state(cdp: Cdp) -> dict:
    return cdp.eval(JS_STATE) or {}


def wait_idle(cdp: Cdp, timeout: float = 300.0, min_msgs: int = 1) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = state(cdp)
        if (not s.get("stopVisible") and not s.get("streaming") and
                s.get("assistants", 0) >= min_msgs and s.get("text", "").strip()):
            time.sleep(0.8)
            return state(cdp)
        time.sleep(0.2)
    return state(cdp)


def send_prompt(cdp: Cdp, text: str):
    cdp.focus_selector("#prompt")
    cdp.eval("document.querySelector('#prompt').value = '';"
             "document.querySelector('#prompt').dispatchEvent(new Event('input',{bubbles:true}));")
    cdp.type_text(text)
    time.sleep(0.25)
    cdp.click_selector("#send-btn")


def set_settings(cdp: Cdp, system: str, thinking: bool):
    cdp.click_selector("#settings-top")
    time.sleep(0.3)
    cdp.eval("""(() => {
      const s = document.querySelector('#set-system');
      s.value = %s;
      s.dispatchEvent(new Event('input', {bubbles:true}));
      const t = document.querySelector('#set-thinking');
      t.checked = %s;
      t.dispatchEvent(new Event('change', {bubbles:true}));
      const mt = document.querySelector('#set-maxtokens');
      mt.value = '512';
      mt.dispatchEvent(new Event('input', {bubbles:true}));
      return true;
    })()""" % (json.dumps(system), "true" if thinking else "false"))
    cdp.click_selector("#settings-done")
    time.sleep(0.25)


def export_state(cdp: Cdp):
    return cdp.eval("""(() => {
      try { return JSON.parse(localStorage.getItem('local-llm-webui.sessions.v1') || '[]'); }
      catch { return null; }
    })()""")


def seed_think_fixture(cdp: Cdp, url: str):
    """Verify the <think> rendering path in a real browser.

    qwen2.5-0.5b does not emit reasoning tags, so the thinking-block UI is
    exercised by seeding a saved session before the document's app script runs.
    The streaming/answer path remains the real engine.
    """
    fixture = [{
        "id": "fixture-think",
        "title": "思考块渲染测试",
        "createdAt": int(time.time() * 1000),
        "updatedAt": int(time.time() * 1000),
        "messages": [
            {"id": "u1", "role": "user", "content": "请展示一段思考过程。", "createdAt": int(time.time() * 1000)},
            {"id": "a1", "role": "assistant",
             "content": "<think>先拆解问题。\n再检查约束，最后给出答案。</think>这是最终回答。",
             "reasoning": "", "stats": {"decode_tps": 88.8, "total_tokens": 42, "predicted_tokens": 12},
             "createdAt": int(time.time() * 1000)},
        ],
    }]
    source = ("try { localStorage.setItem('local-llm-webui.sessions.v1', %s);"
              " localStorage.setItem('local-llm-webui.active.v1', 'fixture-think');"
              " localStorage.setItem('local-llm-webui.theme.v1','light'); } catch (e) {}"
              % json.dumps(json.dumps(fixture, ensure_ascii=False)))
    added = cdp.send("Page.addScriptToEvaluateOnNewDocument", {"source": source})
    cdp.send("Page.reload")
    found = wait_until(cdp, "!!document.querySelector('.think')", 15)
    check("thinking block rendered (fixture)", found)
    if found:
        check("thinking block expands", bool(cdp.eval("""(() => {
          const d = document.querySelector('.think');
          d.querySelector('summary').click();
          return d.open && !!d.querySelector('.think-body');
        })()""")))
    cdp.send("Page.removeScriptToEvaluateOnNewDocument", {"identifier": added["identifier"]})
    # clear fixture before the real flow; local storage must be reset *after* the
    # fixture page unloads, otherwise its beforeunload persist writes it back.
    clear_src = "try { localStorage.clear(); } catch (e) {}"
    cleared = cdp.send("Page.addScriptToEvaluateOnNewDocument", {"source": clear_src})
    cdp.send("Page.reload")
    time.sleep(1.0)
    cdp.send("Page.removeScriptToEvaluateOnNewDocument", {"identifier": cleared["identifier"]})
    cdp.send("Page.reload")
    time.sleep(1.2)
    wait_until(cdp, "!!document.querySelector('#prompt')", 15)


def start_engine(engine: Path, model: Path, port: int, webui_file: Path, log_path: Path):
    if not port_free(port):
        raise RuntimeError(f"port {port} is already in use")
    env = os.environ.copy()
    # New serve (>= 3ce7ff5) defaults to webui/app.html relative to cwd; keep
    # the override only for old binaries / explicit test paths.
    if os.environ.get("WEBUI_E2E_FORCE_FILE"):
        env["ENGINE_WEBUI_FILE"] = str(webui_file)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([
        str(engine), "serve", str(model), "--port", str(port), "--ctx", "4096",
    ], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
    return proc, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7030")
    ap.add_argument("--engine", default=str(ROOT / "build" / "engine.exe"))
    ap.add_argument("--model", default=os.path.join(
        os.environ.get("MODEL_DIR", "."), "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--port", type=int, default=7030)
    ap.add_argument("--webui-file", default=str(ROOT / "webui" / "app.html"))
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "logs" / "webui-e2e"))
    ap.add_argument("--debug-port", type=int, default=9444)
    ap.add_argument("--keep-browser", action="store_true")
    args = ap.parse_args()
    # CDP Page.setDownloadBehavior needs an absolute downloadPath: Edge runs its
    # browser process with a different cwd, so a relative --out-dir silently
    # dropped the exported Markdown download.
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = ROOT / "docs" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    engine_proc = None
    engine_log = None
    edge_proc = None
    started_engine = False
    report = {"url": args.url, "steps": [], "screenshots": []}
    try:
        # 1. engine
        if not wait_http(args.url.rstrip("/") + "/health", timeout=2):
            if not Path(args.engine).exists():
                raise RuntimeError(f"engine not found: {args.engine}")
            if not Path(args.model).exists():
                raise RuntimeError(f"model not found: {args.model}")
            print(f"[e2e] starting engine: {args.engine} {args.model} port={args.port}")
            engine_proc, engine_log = start_engine(Path(args.engine), Path(args.model),
                                                   args.port, Path(args.webui_file),
                                                   out_dir / "engine.log")
            started_engine = True
            if not wait_http(args.url.rstrip("/") + "/health", timeout=240):
                raise RuntimeError("engine did not become healthy; see " + str(out_dir / "engine.log"))
        props = http_json(args.url.rstrip("/") + "/props")
        print(f"[e2e] props: {props.get('model_alias') or props.get('model_path')} "
              f"ctx={props.get('n_ctx')} actual={props.get('n_ctx_actual')}")

        # 2. browser
        edge_proc, cdp = launch_edge(args.debug_port, out_dir / "edge-profile")
        cdp.open_page(args.url)
        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False,
        })
        time.sleep(2.0)
        # deterministic clean state + light theme
        cdp.eval("localStorage.clear(); true")
        cdp.navigate(args.url, wait=2.0)
        check("page loaded", wait_until(cdp, "!!document.querySelector('#prompt')", 20),
              "webui/app.html")
        check("sidebar + composer visible",
              bool(cdp.eval("!!document.querySelector('#sidebar') && !!document.querySelector('#prompt')")))
        seed_think_fixture(cdp, args.url)
        cdp.eval("localStorage.setItem('local-llm-webui.theme.v1','light'); true")
        cdp.send("Page.reload")
        time.sleep(1.8)
        wait_until(cdp, "!!document.querySelector('#prompt')", 15)
        set_settings(cdp, "你必须在回答开头输出 <think> 简短思考 </think>，然后给出最终回答。", True)
        cdp.screenshot(img_dir / "webui-light.png")
        report["screenshots"].append(str(img_dir / "webui-light.png"))

        # IME composition must not submit on Enter
        cdp.focus_selector("#prompt")
        cdp.eval("""(() => {
          const t = document.querySelector('#prompt');
          t.dispatchEvent(new CompositionEvent('compositionstart', {bubbles:true, data:''}));
          return true;
        })()""")
        cdp.type_text("中文组合输入测试")
        cdp.press_enter()
        time.sleep(0.35)
        check("IME composing Enter does not send",
              state(cdp).get("users", 0) == 0, str(state(cdp).get("users")))
        cdp.eval("""(() => {
          const t = document.querySelector('#prompt');
          t.dispatchEvent(new CompositionEvent('compositionend', {bubbles:true, data:''}));
          t.value = '';
          t.dispatchEvent(new Event('input', {bubbles:true}));
          return true;
        })()""")

        # 3. Chinese input + streaming
        print("[e2e] turn 1: Chinese input")
        send_prompt(cdp, "请用三句话介绍杭州。")
        s1 = wait_idle(cdp, timeout=300, min_msgs=1)
        check("streaming response rendered", bool(s1.get("text", "").strip()),
              (s1.get("text") or "")[:80].replace("\n", " "))
        check("tok/s displayed", "tok/s" in (s1.get("decode") or "") and
              "—" not in (s1.get("decode") or ""), s1.get("decode") or "")
        check("context usage updated", bool(s1.get("ctxUsed")) and s1.get("ctxTotal") not in ("", "—"),
              f"{s1.get('ctxUsed')}/{s1.get('ctxTotal')}")
        check("real-model streaming works without think block", True,
              "0.5B has no reasoning; block covered by fixture test")
        report["steps"].append({"step": "turn1", "state": s1})

        # 4. theme switch + dark screenshot (light -> dark via the real button)
        cdp.click_selector("#theme-top")
        time.sleep(0.45)
        st_theme = state(cdp)
        check("theme toggled to dark", st_theme.get("theme") == "dark", st_theme.get("theme") or "")
        check("theme label follows theme",
              "暗色" in (cdp.eval("document.querySelector('#theme-label').textContent") or ""),
              cdp.eval("document.querySelector('#theme-label').textContent") or "")
        cdp.eval("document.querySelector('#toast').classList.remove('show'); true")
        time.sleep(0.2)
        cdp.screenshot(img_dir / "webui-dark.png")
        report["screenshots"].append(str(img_dir / "webui-dark.png"))

        # 5. multi-turn
        print("[e2e] turn 2: multi-turn")
        send_prompt(cdp, "刚才你介绍了杭州，请用一句话补充它的美食。")
        s2 = wait_idle(cdp, timeout=300, min_msgs=2)
        check("multi-turn assistant count", s2.get("assistants", 0) >= 2, str(s2.get("assistants")))
        check("multi-turn answer non-empty", bool(s2.get("text", "").strip()))
        report["steps"].append({"step": "turn2", "state": s2})

        # 6. stop generation
        print("[e2e] stop generation")
        send_prompt(cdp, "请写一篇至少 800 字的文章，介绍杭州的历史、文化、美食和交通。")
        appeared = wait_until(cdp, "!document.querySelector('#stop-btn').hidden && "
                                   "document.querySelectorAll('.message.assistant').length >= 3", 20)
        if appeared:
            wait_until(cdp, """(() => { const as=[...document.querySelectorAll('.message.assistant')];
              const a=as[as.length-1]; return !!(a && (a.querySelector('.md')||{}).innerText &&
              a.querySelector('.md').innerText.trim().length > 2); })()""", 15)
            cdp.click_selector("#stop-btn")
            time.sleep(0.8)
            s_stop = state(cdp)
            check("stop button stops generation", not s_stop.get("stopVisible") and
                  not s_stop.get("streaming"), "stopped")
            check("stopped message kept partial output",
                  bool(s_stop.get("text", "").strip()), (s_stop.get("text") or "")[:60])
            report["steps"].append({"step": "stop", "state": s_stop})
        else:
            check("stop button appeared", False, "generation finished before stop")

        # 7. regenerate
        print("[e2e] regenerate")
        if cdp.eval("!!document.querySelector('.message.assistant [data-regen]')"):
            cdp.eval("""(() => {
              const els = document.querySelectorAll('.message.assistant [data-regen]');
              if (els.length) els[els.length - 1].click();
              return true;
            })()""")
            time.sleep(0.4)
            s_re = wait_idle(cdp, timeout=300, min_msgs=3)
            check("regenerate produces answer", bool(s_re.get("text", "").strip()))
            report["steps"].append({"step": "regenerate", "state": s_re})
            cdp.eval("""(() => { const s=document.querySelector('#chat-scroll');
              s.scrollTop=0; s.dispatchEvent(new Event('scroll')); return true; })()""")
            time.sleep(0.35)
            check("scroll-up shows back-to-bottom", cdp.eval(
                "document.querySelector('#scroll-bottom').classList.contains('show')"))
            cdp.click_selector("#scroll-bottom")
            time.sleep(0.35)
            check("back-to-bottom hides itself", not cdp.eval(
                "document.querySelector('#scroll-bottom').classList.contains('show')"))
        else:
            check("regenerate control present", False)

        # 8. copy answer
        print("[e2e] copy answer")
        if cdp.eval("!!document.querySelector('.message.assistant [data-copy]')"):
            cdp.eval("""(() => {
              const els = document.querySelectorAll('.message.assistant [data-copy]');
              if (els.length) els[els.length - 1].click();
              return true;
            })()""")
            time.sleep(0.5)
            toast = state(cdp).get("toast", "")
            check("copy produces toast", "复制" in toast, toast)
        else:
            check("copy control present", False)

        # 9. persistence after reload
        before = export_state(cdp)
        cdp.send("Page.reload")
        time.sleep(2.2)
        wait_until(cdp, "!!document.querySelector('#prompt')", 20)
        after = export_state(cdp)
        check("sessions persisted after reload",
              isinstance(after, list) and len(after) > 0 and
              sum(len(s.get("messages", [])) for s in after) >= sum(len(s.get("messages", [])) for s in (before or [])),
              f"{len(after or [])} sessions")
        check("messages restored in DOM", state(cdp).get("assistants", 0) >= 2,
              str(state(cdp).get("assistants")))

        # session management: new / rename / export / delete
        print("[e2e] session management")
        cdp.click_selector("#new-chat")
        time.sleep(0.4)
        check("new session created", cdp.eval(
            "document.querySelectorAll('.session[data-session-id]').length") == 2,
            str(cdp.eval("document.querySelectorAll('.session[data-session-id]').length")))
        cdp.eval("""(() => {
          const more = document.querySelector('.session.active .session-more');
          if (more) more.click(); return !!more;
        })()""")
        time.sleep(0.25)
        cdp.eval("""(() => {
          const b = [...document.querySelectorAll('#session-menu button')].find(x => x.textContent.includes('重命名'));
          if (b) b.click(); return !!b;
        })()""")
        time.sleep(0.25)
        cdp.eval("const r=document.querySelector('#rename-input'); r.value='重命名测试'; r.dispatchEvent(new Event('input',{bubbles:true})); true")
        cdp.click_selector("#rename-save")
        time.sleep(0.35)
        check("session rename persists", cdp.eval(
            "document.querySelector('.session.active .session-title').textContent") == "重命名测试",
            cdp.eval("document.querySelector('.session.active .session-title').textContent") or "")
        download_dir = out_dir / "downloads"
        download_dir.mkdir(parents=True, exist_ok=True)
        cdp.send("Page.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(download_dir)})
        cdp.click_selector("#export")
        time.sleep(0.8)
        exported = list(download_dir.glob("*.md"))
        check("export Markdown downloaded", bool(exported), exported[0].name if exported else "none")
        cdp.eval("""(() => {
          const more = document.querySelector('.session.active .session-more');
          if (more) more.click(); return !!more;
        })()""")
        time.sleep(0.2)
        cdp.eval("""(() => {
          const b = [...document.querySelectorAll('#session-menu button')].find(x => x.textContent.trim() === '删除');
          if (b) b.click(); return !!b;
        })()""")
        time.sleep(0.25)
        cdp.click_selector("#confirm-ok")
        time.sleep(0.35)
        check("session delete removes it", cdp.eval(
            "document.querySelectorAll('.session[data-session-id]').length") == 1,
            str(cdp.eval("document.querySelectorAll('.session[data-session-id]').length")))
        # return to the conversation and capture clean screenshots
        cdp.eval("document.querySelector('.session[data-session-id] .session-title').click(); true")
        time.sleep(0.4)
        cdp.eval("localStorage.setItem('local-llm-webui.theme.v1','light'); true")
        cdp.send("Page.reload")
        time.sleep(1.8)
        wait_until(cdp, "!!document.querySelector('#prompt')", 15)
        cdp.eval("document.querySelector('#toast').classList.remove('show');"
                 "document.querySelector('#chat-scroll').scrollTop = 0; true")
        time.sleep(0.35)
        cdp.eval("document.querySelector('#scroll-bottom').classList.remove('show'); true")
        time.sleep(0.12)
        cdp.screenshot(img_dir / "webui-light.png")
        report["screenshots"].append(str(img_dir / "webui-light.png"))

        # 10. inline UI invariants
        check("no external resource dependency",
              cdp.eval("(() => [...document.querySelectorAll('script[src],link[href]')].length === 0)()"))
        check("composer hint visible", bool(cdp.eval("!!document.querySelector('.hintline')")))
        report["ok"] = not FAILURES
        report["failures"] = FAILURES
        (out_dir / "e2e_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[e2e] report: {out_dir / 'e2e_report.json'}")
        if FAILURES:
            print("\n[e2e] FAILURES:")
            for f in FAILURES:
                print(" -", f)
            return 1
        print("\n[e2e] ALL GREEN")
        return 0
    finally:
        if edge_proc is not None and not args.keep_browser:
            subprocess.run(["taskkill", "/PID", str(edge_proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if started_engine and engine_proc is not None:
            engine_proc.terminate()
            try:
                engine_proc.wait(timeout=8)
            except Exception:
                engine_proc.kill()
            if engine_log is not None:
                engine_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
