# -*- coding: utf-8 -*-
"""Render/escaping regression check for webui/app.html (headless Edge + CDP).

Seeds a conversation through Page.addScriptToEvaluateOnNewDocument (so the app
sees it on first load) and asserts on the rendered DOM/CSS: HTML escaping of
untrusted model/user text, no double-escaping of inline code, code blocks
preserving `<`/`&&`, markdown emphasis, and theme-following bubble contrast.

Requires a running engine serving the UI, e.g.:
  engine.exe serve "$MODEL_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf" --port 7030
  python tools/webui_render_check.py --url http://127.0.0.1:7030/ --theme dark

Exit code 0 = all checks pass.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import webui_e2e as E  # type: ignore

KS = "local-llm-webui.sessions.v1"
KA = "local-llm-webui.active.v1"
KT = "local-llm-webui.theme.v1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7030/")
    ap.add_argument("--port", type=int, default=9340)
    ap.add_argument("--theme", default="dark")
    ap.add_argument("--shot", default="")
    a = ap.parse_args()

    profile = Path(tempfile.mkdtemp(prefix="webui-render-"))
    E.shutil.rmtree(profile, ignore_errors=True)
    proc = E.launch_edge(a.port, profile)
    try:
        c = E.Cdp(a.port)
        c.wait_ready()
        c.open_page("about:blank")
        now = int(time.time() * 1000)
        sess = [{
            "id": "t1", "title": "lead-title", "createdAt": now,
            "messages": [
                {"id": "u1", "role": "user", "createdAt": now,
                 "content": "测试 <script>alert(1)</script> <b>x</b> & 中文"},
                {"id": "a1", "role": "assistant", "createdAt": now,
                 "content": "行内 `<b>&</b>` **粗** *斜*\n```js\nconst a = 1 < 2 && \"x\";\n```\n"},
            ],
        }]
        seed = ("try{localStorage.setItem(%s,%s);localStorage.setItem(%s,%s);localStorage.setItem(%s,%s);}catch(e){}"
                % (json.dumps(KS), json.dumps(json.dumps(sess, ensure_ascii=False)),
                   json.dumps(KA), json.dumps("t1"),
                   json.dumps(KT), json.dumps(a.theme)))
        c.send("Page.addScriptToEvaluateOnNewDocument", {"source": seed})
        c.navigate(a.url + "?lead=1", wait=2.2)

        js = lambda e: c.eval(e, await_promise=False)
        html = js("document.querySelector('#messages').innerHTML")
        ub = js("getComputedStyle(document.querySelector('.message.user .body')).backgroundColor")
        uf = js("getComputedStyle(document.querySelector('.message.user .body')).color")
        bb = js("getComputedStyle(document.body).backgroundColor")
        inl = js("(document.querySelector('.message.assistant .md code.inline')||{}).textContent||''")
        code = js("(document.querySelector('.message.assistant .md pre code')||{}).textContent||''")
        scr = js("document.querySelectorAll('#messages script').length")
        st = js("document.querySelectorAll('.message.assistant .md strong').length")
        em = js("document.querySelectorAll('.message.assistant .md em').length")

        want_dark = a.theme == "dark"
        checks = [
            ("no <script> node injected", scr == 0, str(scr)),
            ("user text escaped in DOM", "&lt;script&gt;" in html, ""),
            ("inline code shows literal <b>&</b>", inl == "<b>&</b>", repr(inl)),
            ("no double-escape in html", "&amp;lt;" not in html and "&amp;amp;" not in html,
             "double-escaped" if "&amp;lt;" in html else "ok"),
            ("code block preserves < and &&", '1 < 2 && "x"' in code, repr(code[:40])),
            ("markdown strong", st >= 1, str(st)),
            ("markdown em", em >= 1, str(em)),
            ("user bubble bg follows theme",
             ("23, 23, 24" in ub) if want_dark else ("245, 245, 245" in ub or "255" in ub), ub),
            ("user bubble text contrast",
             ("236" in uf) if want_dark else ("17, 17, 17" in uf or "17,17,17" in uf), uf),
        ]
        print("== lead spot-check (%s) == body:%s bubble:%s/%s" % (a.theme, bb, ub, uf))
        ok = True
        for name, cond, detail in checks:
            print(("  [PASS] " if cond else "  [FAIL] ") + name + (" — " + detail if detail else ""))
            ok = ok and cond
        if a.shot:
            c.screenshot(Path(a.shot))
            print("  shot:", a.shot)
        try:
            c.send("Browser.close")
        except Exception:
            pass
        print("RESULT:", "GREEN" if ok else "RED")
        return 0 if ok else 1
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
