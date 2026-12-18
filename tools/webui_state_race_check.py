#!/usr/bin/env python3
"""Browser checks for the chat webui: thinking-state restore and request lifecycle.

Unlike tools/webui_e2e.py this does not need engine.exe or a model: a tiny
in-process mock engine serves webui/app.html plus /health, /props and a
scripted SSE /v1/chat/completions endpoint.  Headless Edge is driven over CDP.

Covers the v0.1.14 fixes:
  * thinking (thinkOpen) survives reload / session switch / message deletion
    and is linked to its message by stable data-message-id, not by index;
  * auto-expand while streaming, a manual collapse is remembered (thinkTouched);
  * request-id lifecycle: the finally of an aborted request never clears the
    busy state or controller of a newer request; Stop only cancels the request
    that is active at that moment; SSE parsing and error handling still work.

Run:  python tools/webui_state_race_check.py [--debug-port 9333]
Exit code 0 = all checks passed.
"""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from webui_e2e import Cdp, launch_edge, wait_until  # noqa: E402

APP = ROOT / "webui" / "app.html"
OUT = ROOT / "build" / "webui_state_race"
FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name + (f": {detail}" if detail else ""))
    return bool(condition)


# --------------------------------------------------------------------------
# mock engine
# --------------------------------------------------------------------------
class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []
        self.seq = 0

    def add(self, kind, user):
        with self.lock:
            self.seq += 1
            req = {"seq": self.seq, "kind": kind, "user": user, "aborted": False,
                   "finished": False, "started": time.time(), "ended": None}
            self.requests.append(req)
            return req

    def snapshot(self):
        with self.lock:
            return [dict(r) for r in self.requests]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the output readable
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            data = APP.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except OSError:
                pass
        elif path == "/health":
            self._json(200, {"status": "ok"})
        elif path == "/props":
            self._json(200, {"model_alias": "mock-webui", "n_ctx": 4096})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}
        msgs = body.get("messages") or []
        last = ""
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                last = str(m.get("content") or "")
                break
        if "SLOW" in last:
            kind = "slow"
        elif "MID" in last:
            kind = "mid"
        elif "ERR" in last:
            kind = "err"
        else:
            kind = "fast"
        req = self.server.state.add(kind, last)
        if kind == "err":
            self._json(500, {"error": {"message": "模拟 500 故障"}})
            req["finished"] = True
            req["ended"] = time.time()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        w = self.wfile

        def frame(delta=None, **extra):
            o = {"choices": [{"delta": delta or {}}]}
            o.update(extra)
            return ("data: " + json.dumps(o, ensure_ascii=False) + "\n\n").encode("utf-8")

        try:
            if kind == "slow":
                for i in range(120):
                    w.write(frame({"reasoning_content": f"慢速思考第{i}段。"}))
                    w.flush()
                    time.sleep(0.12)
                w.write(frame({"content": "慢速请求最终回答。"}))
                w.flush()
            elif kind == "mid":
                w.write(frame({"reasoning_content": "中速思考。"}))
                w.flush()
                time.sleep(0.9)
                w.write(frame({"content": "中速回答完成。"}))
                w.flush()
            else:
                w.write(frame({"reasoning_content": "快速思考。"}))
                w.flush()
                w.write(frame({"content": "快速回答完成。"}))
                w.flush()
            w.write(frame({"content": ""}, usage={"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}))
            w.flush()
            w.write(frame({}, timings={"predicted_ms": 90, "predicted_per_second": 100.0}))
            w.flush()
            w.write(b"data: [DONE]\n\n")
            w.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            req["aborted"] = True
        finally:
            req["finished"] = True
            req["ended"] = time.time()


# --------------------------------------------------------------------------
# page helpers
# --------------------------------------------------------------------------
JS_STATE = r"""(() => {
  const q = (s) => document.querySelector(s);
  const assistants = [...document.querySelectorAll('.message.assistant')];
  const last = assistants[assistants.length - 1] || null;
  return {
    sessions: [...document.querySelectorAll('.session[data-session-id]')].map(r => ({
      id: r.dataset.sessionId,
      title: (r.querySelector('.session-title') || {}).textContent || '',
      active: r.classList.contains('active'),
    })),
    users: [...document.querySelectorAll('.message.user')].map(a => a.dataset.messageId),
    assistants: assistants.map(a => a.dataset.messageId),
    think: [...document.querySelectorAll('.think')].map(d => ({
      id: (d.closest('[data-message-id]') || {dataset: {}}).dataset.messageId || '',
      open: !!d.open,
    })),
    lastText: last ? ((last.querySelector('.md') || {}).innerText || '').trim() : '',
    lastCaret: last ? !!last.querySelector('.caret') : false,
    lastStats: last ? ((last.querySelector('.stats') || {}).innerText || '').trim() : '',
    system: [...document.querySelectorAll('.message.system')].map(a => (a.innerText || '').replace(/\s+/g, ' ').trim()),
    stopHidden: !!q('#stop-btn') && q('#stop-btn').hidden,
    sendText: (q('#send-btn') || {}).textContent || '',
    sendDisabled: !!(q('#send-btn') || {}).disabled,
    prompt: (q('#prompt') || {}).value || '',
    toast: (q('#toast') || {}).textContent || '',
  };
})()"""

JS_SESSIONS = r"""(() => { try { return JSON.parse(localStorage.getItem('local-llm-webui.sessions.v1') || '[]'); } catch { return null; } })()"""


def state(cdp):
    return cdp.eval(JS_STATE) or {}


def stored(cdp):
    return cdp.eval(JS_SESSIONS) or []


def active_stored(cdp):
    return cdp.eval(r"""(() => {
      const id = localStorage.getItem('local-llm-webui.active.v1');
      const all = JSON.parse(localStorage.getItem('local-llm-webui.sessions.v1') || '[]');
      return all.find(s => s.id === id) || null;
    })()""")


def wait_state(cdp, pred, timeout=8.0, interval=0.1):
    t0 = time.time()
    s = state(cdp)
    while time.time() - t0 < timeout:
        s = state(cdp)
        if pred(s):
            return s
        time.sleep(interval)
    return s


def send_prompt(cdp, text):
    """Type into #prompt and click send in one JS task (scroll/follow irrelevant)."""
    cdp.eval(r"""(() => {
      const p = document.querySelector('#prompt');
      p.value = %s;
      p.dispatchEvent(new Event('input', {bubbles: true}));
      document.querySelector('#send-btn').click();
    })()""" % json.dumps(text, ensure_ascii=False))


def seed_storage(cdp, sessions, active, expect):
    src = ("try{localStorage.setItem('local-llm-webui.sessions.v1',%s);"
           "localStorage.setItem('local-llm-webui.active.v1',%s);"
           "localStorage.setItem('local-llm-webui.theme.v1','light');}catch(e){}"
           % (json.dumps(json.dumps(sessions, ensure_ascii=False)), json.dumps(active)))
    added = cdp.send("Page.addScriptToEvaluateOnNewDocument", {"source": src})
    cdp.send("Page.reload")
    ok = wait_until(cdp, expect, 15)
    time.sleep(0.25)
    cdp.send("Page.removeScriptToEvaluateOnNewDocument", {"identifier": added["identifier"]})
    return ok


def plain_reload(cdp, expect):
    cdp.send("Page.reload")
    return wait_until(cdp, expect, 15)


def think_map(s):
    return {t["id"]: t["open"] for t in s.get("think", [])}


def click_session(cdp, title):
    return cdp.eval("""(() => {
      const b = [...document.querySelectorAll('.session-title')].find(x => x.textContent === %s);
      if (!b) return false;
      b.click();
      return true;
    })()""" % json.dumps(title, ensure_ascii=False))


def toggle_think(cdp, message_id):
    """Click the <summary> of the thinking block inside a message article."""
    return cdp.eval("""(() => {
      const a = document.querySelector('article[data-message-id="%s"]');
      const d = a && a.querySelector('details.think');
      if (!d) return null;
      d.querySelector('summary').click();
      return d.open;
    })()""" % message_id)


def fixture_sessions(now):
    sess_a = {
        "id": "sess-a", "title": "会话 A", "createdAt": now - 10000, "updatedAt": now - 1000,
        "messages": [
            {"id": "u1", "role": "user", "content": "第一个问题", "createdAt": now - 9000},
            {"id": "a1", "role": "assistant", "content": "第一个回答。",
             "reasoning": "第一段思考：先拆解问题。", "thinkOpen": True,
             "stats": {"decode_tps": 42.0, "total_tokens": 20, "predicted_tokens": 8},
             "createdAt": now - 8000},
            {"id": "sys1", "role": "system", "content": "旧系统提示", "error": "旧错误", "createdAt": now - 7500},
            {"id": "a2-noreason", "role": "assistant", "content": "没有思考过程的回答。",
             "reasoning": "", "createdAt": now - 7000},
            {"id": "u2", "role": "user", "content": "第二个问题", "createdAt": now - 6000},
            {"id": "a3", "role": "assistant", "content": "第三个回答。",
             "reasoning": "第二段思考：核对约束。", "thinkOpen": False, "createdAt": now - 5000},
        ],
    }
    sess_b = {
        "id": "sess-b", "title": "会话 B", "createdAt": now - 20000, "updatedAt": now - 20000,
        "messages": [
            {"id": "b-u1", "role": "user", "content": "B 的问题"},
            {"id": "b-a1", "role": "assistant", "content": "B 的回答",
             "reasoning": "B 的思考过程", "thinkOpen": True},
        ],
    }
    return [sess_a, sess_b]


# --------------------------------------------------------------------------
# test stages
# --------------------------------------------------------------------------
def stage_thinking(cdp):
    print("\n== Task 3: thinking state restore / stable message ids ==")
    now = int(time.time() * 1000)
    sessions = fixture_sessions(now)
    ok = seed_storage(cdp, sessions, "sess-a", "document.querySelectorAll('.message').length >= 6")
    check("fixture page loads", ok)
    if not ok:
        return
    s = state(cdp)
    tm = think_map(s)
    check("stable ids: articles carry data-message-id",
          s["assistants"] == ["a1", "a2-noreason", "a3"] and s["users"] == ["u1", "u2"],
          f"assistants={s['assistants']} users={s['users']}")
    check("rules: only messages with reasoning render a thinking block",
          [t["id"] for t in s["think"]] == ["a1", "a3"], str(s["think"]))
    check("reload restores thinkOpen=true (a1) without opening a3",
          tm == {"a1": True, "a3": False}, str(tm))
    check("session A is active", [x["title"] for x in s["sessions"] if x["active"]] == ["会话 A"], str(s["sessions"]))

    # --- switch sessions: state must follow the message id, not an index ---
    if check("switch to session B", click_session(cdp, "会话 B")):
        time.sleep(0.25)
        sb = state(cdp)
        check("session B thinking restored after switch",
              think_map(sb) == {"b-a1": True}, str(think_map(sb)))
    if check("switch back to session A", click_session(cdp, "会话 A")):
        time.sleep(0.25)
        sa = state(cdp)
        check("session A thinking restored after switching back",
              think_map(sa) == {"a1": True, "a3": False}, str(think_map(sa)))

    # --- toggle -> persist -> real reload ---
    r = toggle_think(cdp, "a3")
    time.sleep(0.45)
    st = stored(cdp)
    by_id = {}
    for sess in st:
        for m in sess.get("messages", []):
            by_id[(sess["id"], m.get("id"))] = m
    check("toggle a3 opens its details", r is True)
    check("toggle persists thinkOpen on the right message only",
          by_id.get(("sess-a", "a3"), {}).get("thinkOpen") is True
          and by_id.get(("sess-a", "a1"), {}).get("thinkOpen") is True
          and not by_id.get(("sess-a", "a2-noreason"), {}).get("thinkOpen"),
          str([(k[1], v.get("thinkOpen")) for k, v in by_id.items() if k[0] == "sess-a"]))
    check("reload keeps toggled thinking state",
          plain_reload(cdp, "!!document.querySelector('.message.assistant')") and
          wait_until(cdp, "document.querySelectorAll('.think').length === 2", 5))
    sa = state(cdp)
    check("after reload: a1 open + a3 open", think_map(sa) == {"a1": True, "a3": True}, str(think_map(sa)))
    click_session(cdp, "会话 B")
    time.sleep(0.2)
    check("after reload: session B still open", think_map(state(cdp)) == {"b-a1": True})
    click_session(cdp, "会话 A")
    time.sleep(0.2)

    # --- delete messages by editing an earlier user message ---
    clicked = cdp.eval(r"""(() => {
      const a = document.querySelector('article[data-message-id="u2"]');
      const b = a && a.querySelector('[data-edit]');
      if (!b) return false;
      b.click();
      return !!a.querySelector('textarea');
    })()""")
    check("edit button opens the editor", clicked)
    cdp.eval(r"""(() => {
      const a = document.querySelector('article[data-message-id="u2"]');
      const ta = a.querySelector('textarea');
      ta.value = '第二个问题（改）';
      ta.dispatchEvent(new Event('input', {bubbles: true}));
      a.querySelector('.btn.primary').click();
    })()""")
    s = wait_state(cdp, lambda x: (not x["stopHidden"]) and x["lastCaret"] is False and
                   len(x["assistants"]) == 3 and "快速回答完成" in x["lastText"], 10)
    check("edit-save truncates later messages and completes a new answer",
          len(s["assistants"]) == 3 and "快速回答完成" in s["lastText"] and not s["lastCaret"],
          f"assistants={s['assistants']} text={s['lastText']!r}")
    check("surviving a1 keeps open state; removed a3 and its thinking block are gone",
          think_map(s) == {"a1": True, s["assistants"][-1]: True},
          str(think_map(s)))
    check("new assistant gets its own message id",
          s["assistants"][0] == "a1" and s["assistants"][1] == "a2-noreason" and
          s["assistants"][2] not in ("a1", "a2-noreason", "a3"), str(s["assistants"]))
    check("streamed answer has usage stats: 100 tok/s, 16 tokens",
          "100 tok/s" in s["lastStats"] and "16 tokens" in s["lastStats"], s["lastStats"])

    # --- collapse survives reload too ---
    toggle_think(cdp, "a1")
    time.sleep(0.45)
    st = stored(cdp)
    m1 = next(m for sess in st if sess["id"] == "sess-a" for m in sess["messages"] if m.get("id") == "a1")
    check("collapse persists thinkOpen=false", m1.get("thinkOpen") is False, str(m1.get("thinkOpen")))
    check("reload after collapse", plain_reload(cdp, "document.querySelectorAll('.think').length === 2"))
    sa = state(cdp)
    check("a1 stays collapsed, new assistant stays open after reload",
          think_map(sa) == {"a1": False, sa["assistants"][-1]: True}, str(think_map(sa)))

    # --- streaming auto-expand + manual collapse remembered ---
    cdp.eval("document.querySelector('#new-chat').click()")
    time.sleep(0.2)
    send_prompt(cdp, "SLOW 自动展开测试")
    ok = wait_until(cdp, "document.querySelectorAll('.think').length === 1 && document.querySelector('.think').open", 6)
    check("reasoning stream auto-expands its thinking block", ok)
    toggle_think(cdp, state(cdp)["assistants"][-1])
    time.sleep(0.5)
    s = state(cdp)
    check("manual collapse stays collapsed while more reasoning keeps arriving",
          bool(s["think"]) and s["think"][0]["open"] is False, str(s["think"]))
    cdp.eval("document.querySelector('#stop-btn').click()")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and len(x["think"]) == 1, 5)
    act = active_stored(cdp) or {}
    am = (act.get("messages") or [])[-1] if act.get("messages") else {}
    check("stop marks the message stopped and clears streaming", am.get("stopped") is True and am.get("streaming") is False,
          str({k: am.get(k) for k in ("stopped", "streaming", "thinkOpen", "thinkTouched")}))
    check("collapsed state stored: thinkOpen=false, thinkTouched=true",
          am.get("thinkOpen") is False and am.get("thinkTouched") is True,
          str({k: am.get(k) for k in ("thinkOpen", "thinkTouched")}))
    check("reload after collapse during streaming", plain_reload(cdp, "document.querySelectorAll('.think').length === 1"))
    sa = state(cdp)
    check("collapsed thinking stays collapsed after reload", sa["think"][0]["open"] is False, str(sa["think"]))

    # --- delete a session that has restored thinking state (session-level delete;
    #     message-level deletion is the edit-and-truncate path covered above) ---
    before_ids = [x.get("id") for x in stored(cdp)]
    click_session(cdp, "会话 B")
    s = wait_state(cdp, lambda x: any(y["title"] == "会话 B" and y["active"] for y in x["sessions"])
                   and len(x["think"]) == 1, 4)
    check("switch to session B before delete (open thinking restored)",
          bool(s["think"]) and s["think"][0]["open"] is True, str(s["think"]))
    clicked = cdp.eval("""(() => {
      const row = document.querySelector('.session.active .session-more'); if (!row) return false; row.click();
      const menu = document.getElementById('session-menu'); if (!menu) return false;
      const b = [...menu.querySelectorAll('button')].find(x => x.textContent === '删除'); if (!b) return false; b.click();
      const ok = document.getElementById('confirm-ok'); if (!ok) return false; ok.click(); return true; })()""")
    check("delete session via menu + confirm", clicked is True, str(clicked))
    time.sleep(0.3)
    after = stored(cdp)
    s = state(cdp)
    check("deleted session is removed from storage and sidebar",
          "sess-b" not in [x.get("id") for x in after]
          and all(y["title"] != "会话 B" for y in s["sessions"])
          and len(s["sessions"]) == len(before_ids) - 1,
          f"stored={[x.get('id') for x in after]} ui={[y['title'] for y in s['sessions']]}")
    check("surviving session after delete keeps its own thinking state",
          len(s["think"]) == 1 and s["think"][0]["open"] is False, str(s["think"]))
    check("reload after delete", plain_reload(
        cdp, "document.querySelectorAll('.session').length === %d" % (len(before_ids) - 1)))
    sa = state(cdp)
    check("reload after session delete: gone session stays gone, thinking intact",
          all(y["title"] != "会话 B" for y in sa["sessions"])
          and len(sa["think"]) == 1 and sa["think"][0]["open"] is False, str(sa["think"]))

    cdp.eval("document.querySelector('#new-chat').click()")
    time.sleep(0.2)


def stage_request_race(cdp, mock):
    print("\n== Task 4: HTTP request cancellation race (request id lifecycle) ==")
    cdp.eval("document.querySelector('#new-chat').click()")
    time.sleep(0.2)
    before = len(mock.snapshot())

    # 1) Start a slow request, then stop it AND send a new one in the same JS task,
    #    so the aborted request's finally runs after the new request became current.
    send_prompt(cdp, "SLOW 旧请求")
    ok = wait_until(cdp, "!document.querySelector('#stop-btn').hidden && document.querySelectorAll('.think').length === 1", 6)
    check("slow request streaming (stop button visible, reasoning arrived)", ok)
    cdp.eval(r"""(() => {
      document.querySelector('#stop-btn').click();           // abort request 1
      const p = document.querySelector('#prompt');
      p.value = 'MID 新请求';
      p.dispatchEvent(new Event('input', {bubbles: true}));  // busy is false -> send enabled
      document.querySelector('#send-btn').click();           // request 2 starts in the same task
      window.__raceProbe = null;
      setTimeout(() => {
        const as = [...document.querySelectorAll('.message.assistant')];
        const last = as[as.length - 1];
        window.__raceProbe = {
          sendText: (document.querySelector('#send-btn') || {}).textContent || '',
          stopHidden: !!(document.querySelector('#stop-btn') || {}).hidden,
          caret: !!(last && last.querySelector('.caret')),
          assistants: as.length,
        };
      }, 180);
      return true;
    })()""")
    time.sleep(0.5)
    probe = cdp.eval("window.__raceProbe")
    check("old request's finally does NOT clear the new request's busy/controller",
          isinstance(probe, dict) and probe.get("sendText") == "生成中"
          and probe.get("stopHidden") is False and probe.get("caret") is True,
          str(probe))
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and "中速回答完成" in x["lastText"], 8)
    check("new request finishes normally after the aborted one finalized",
          "中速回答完成" in s["lastText"] and s["stopHidden"] and s["sendText"] == "发送",
          f"text={s['lastText']!r} stopHidden={s['stopHidden']} send={s['sendText']}")
    act = active_stored(cdp) or {}
    msgs = act.get("messages") or []
    first = next((m for m in msgs if m.get("role") == "assistant" and m.get("id") == s["assistants"][0]), {})
    check("old assistant is marked stopped, new assistant completed",
          first.get("stopped") is True and first.get("streaming") is False
          and msgs[-1].get("streaming") is False and "中速回答完成" in msgs[-1].get("content", ""),
          str({k: first.get(k) for k in ("stopped", "streaming", "thinkOpen")}))
    reqs = mock.snapshot()
    check("mock saw exactly the slow and mid requests of the race",
          [r["kind"] for r in reqs[before:]] == ["slow", "mid"],
          f"before={before} now={len(reqs)} kinds={[r['kind'] for r in reqs[before:]]}")

    # 2) Stop aborts only the active request and still works after the race.
    expect_assistants = len(state(cdp)["assistants"]) + 1
    send_prompt(cdp, "SLOW 只取消当前")
    ok = wait_until(cdp, "!document.querySelector('#stop-btn').hidden && document.querySelectorAll('.message.assistant').length === 3", 6)
    ok = ok and wait_until(cdp, "document.querySelector('.message.assistant:last-child .think') !== null", 4)
    check("third request streaming", ok)
    cdp.eval("document.querySelector('#stop-btn').click()")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and len(x["assistants"]) == expect_assistants, 5)
    act = active_stored(cdp) or {}
    lastm = (act.get("messages") or [])[-1]
    check("stop cancels the active request (stopped message, no caret, idle UI)",
          lastm.get("stopped") is True and lastm.get("streaming") is False and s["stopHidden"] and s["sendText"] == "发送",
          f"stopped={lastm.get('stopped')} streaming={lastm.get('streaming')} stopHidden={s['stopHidden']}")
    content_at_stop = lastm.get("content", "")
    time.sleep(0.6)
    act2 = active_stored(cdp) or {}
    lastm2 = (act2.get("messages") or [])[-1]
    check("no content is appended after Stop", lastm2.get("content", "") == content_at_stop,
          f"{content_at_stop!r} -> {lastm2.get('content')!r}")
    # previous completed answer must be untouched
    prev = [m for m in (act2.get("messages") or []) if m.get("role") == "assistant"][1]
    check("Stop did not touch the previously completed answer",
          "中速回答完成" in prev.get("content", "") and prev.get("stopped") is False,
          str(prev.get("content"))[:60])
    time.sleep(0.4)
    z = mock.snapshot()
    aborted = [r for r in z if r["kind"] == "slow"]
    check("server observed client abort for at least one slow request",
          any(r["aborted"] for r in aborted), str([(r["seq"], r["aborted"]) for r in aborted]))

    # 3) Error handling (HTTP 500) is preserved and the UI recovers.
    send_prompt(cdp, "ERR 触发错误")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and len(x["system"]) >= 1, 6)
    check("HTTP 500 shows the system error message with the server detail",
          any("HTTP 500" in t and "模拟 500 故障" in t for t in s["system"]), str(s["system"]))
    check("UI is idle again after an error", s["stopHidden"] and s["sendText"] == "发送")
    send_prompt(cdp, "FAST 错误后恢复")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and "快速回答完成" in x["lastText"], 6)
    check("request after error completes normally (SSE intact)",
          "快速回答完成" in s["lastText"] and "100 tok/s" in s["lastStats"],
          f"{s['lastText']!r} / {s['lastStats']}")

    # 4) Concurrent-safety: stopping the newer request leaves the old one's state alone.
    cdp.eval("document.querySelector('#new-chat').click()")
    time.sleep(0.2)
    send_prompt(cdp, "SLOW 旧请求 B")
    ok = wait_until(cdp, "!document.querySelector('#stop-btn').hidden && document.querySelectorAll('.think').length === 1", 6)
    cdp.eval(r"""(() => {
      document.querySelector('#stop-btn').click();
      const p = document.querySelector('#prompt');
      p.value = 'MID 新请求 B';
      p.dispatchEvent(new Event('input', {bubbles: true}));
      document.querySelector('#send-btn').click();
    })()""")
    time.sleep(0.35)
    # now stop the *new* request while it is streaming
    cdp.eval("document.querySelector('#stop-btn').click()")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"], 5)
    act = active_stored(cdp) or {}
    msgs = act.get("messages") or []
    asst = [m for m in msgs if m.get("role") == "assistant"]
    check("Stop after the race cancels the NEW active request, not the stale one",
          len(asst) == 2 and asst[0].get("stopped") is True and asst[1].get("stopped") is True
          and asst[1].get("streaming") is False,
          str([(m.get("stopped"), m.get("streaming"), m.get("content", "")[:20]) for m in asst]))

    # 5) A normal request still works at the end.
    send_prompt(cdp, "FAST 收尾")
    s = wait_state(cdp, lambda x: x["stopHidden"] and not x["lastCaret"] and "快速回答完成" in x["lastText"], 6)
    check("UI remains usable after stop/race sequences",
          "快速回答完成" in s["lastText"] and s["sendText"] == "发送" and s["stopHidden"], s["lastText"][:40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug-port", type=int, default=9333)
    ap.add_argument("--keep-browser", action="store_true")
    args = ap.parse_args()
    if not APP.exists():
        print(f"missing {APP}")
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    mock = MockState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.state = mock
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    print(f"mock engine: {url}  (app: {APP})")

    edge_proc = None
    cdp = None
    try:
        edge_proc, cdp = launch_edge(args.debug_port, OUT / "edge-profile")
        cdp.open_page(url)
        if not wait_until(cdp, "!!document.querySelector('#prompt') && document.querySelectorAll('.message').length === 0", 20):
            print("page did not load")
            return 2
        time.sleep(0.4)
        stage_thinking(cdp)
        cdp.screenshot(OUT / "thinking-restored.png")
        stage_request_race(cdp, mock)
        cdp.screenshot(OUT / "request-race-final.png")
    finally:
        if edge_proc is not None and not args.keep_browser and cdp is not None:
            subprocess.run(["taskkill", "/PID", str(edge_proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass

    print(f"\n{'ALL PASS' if not FAILURES else 'FAILURES: ' + str(len(FAILURES))}")
    for f in FAILURES:
        print(" - " + f)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
