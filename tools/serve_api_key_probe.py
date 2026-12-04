# -*- coding: utf-8 -*-
"""End-to-end API-key acceptance probe for `engine serve` (audit v0.1.9 #2).

Starts a CPU-only 0.5B server bound to 0.0.0.0 and checks the auth matrix through
real HTTP: loopback vs LAN clients x no key / wrong key / correct key, /health
exemption, --require-auth-for-loopback, and the no-key backward-compatible path.
Also asserts the startup log prints only "API key enabled (N chars)" (never the key).

Usage:
  MODEL_DIR=<models dir> python tools/serve_api_key_probe.py [--binary build/engine.exe]
Writes build/logs/api_key_probe.json.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

TOKEN = "v019-probe-token-7f3a"
MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
RESULTS = []


def model_path():
    base = os.environ.get("MODEL_DIR", "")
    if not base:
        raise SystemExit("set MODEL_DIR to your models directory")
    return str(Path(base) / MODEL)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packet is sent for UDP connect
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def req(url, headers=None, timeout=10, data=None):
    r = urllib.request.Request(url, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return {"status": resp.status, "body": resp.read().decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body": e.read().decode("utf-8", "replace")}
    except Exception as e:
        return {"status": None, "error": repr(e)}


def record(name, ok, detail="", evidence=None):
    RESULTS.append({"case": name, "pass": bool(ok), "detail": detail,
                    "evidence": evidence})
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")


def wait_health(port, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if req(f"http://127.0.0.1:{port}/health", timeout=2)["status"] == 200:
            return True
        time.sleep(0.4)
    return False


class Server:
    def __init__(self, binary, port, extra_args):
        self.log_path = Path(f"build/logs/api_key_server_{port}.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [binary, "serve", model_path(), "--host", "0.0.0.0", "--port", str(port),
             "--ctx", "256", "--gpu-layers", "0", "--threads", "4", "--no-interactive",
             *extra_args],
            stdout=self.log, stderr=subprocess.STDOUT)


def stop(server):
    try:
        server.proc.kill()
    except Exception:
        pass
    try:
        server.proc.wait(timeout=20)
    except Exception:
        pass
    server.log.close()


def server_log(server):
    try:
        return server.log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def run_matrix(port, api_key, require_loopback=False):
    """Run the auth matrix against a live server and return failures."""
    base = f"http://127.0.0.1:{port}"
    lan = f"http://{lan_ip()}:{port}"
    hdr = {"Content-Type": "application/json"}

    def tok(value):
        return {**hdr, "Authorization": f"Bearer {value}"}

    r = req(f"{base}/health")
    record("loopback /health (no key)", r["status"] == 200, f"status={r['status']}")
    r = req(f"{base}/v1/models")
    if api_key and require_loopback:
        record("loopback /v1/models requires key when --require-auth-for-loopback",
               r["status"] == 401, f"status={r['status']}")
        r = req(f"{base}/v1/models", tok(api_key))
        record("loopback /v1/models with Bearer (require-loopback)",
               r["status"] == 200, f"status={r['status']}")
    else:
        record("loopback /v1/models exempt from key", r["status"] == 200,
               f"status={r['status']}")

    # LAN reachability: Windows firewall may reject same-host LAN connections; treat
    # that as a SKIP (recorded) rather than a false failure, but still verify the
    # loopback matrix above.
    lan_health = req(f"{lan}/health", timeout=5)
    if lan_health["status"] != 200:
        record("LAN reachability", False,
               f"cannot reach {lan}: {lan_health.get('error') or lan_health['status']}; "
               "LAN auth matrix SKIPPED (firewall?)")
        return
    record("LAN /health (no key) stays public", lan_health["status"] == 200,
           f"status={lan_health['status']}")

    if api_key:
        r = req(f"{lan}/v1/models")
        record("LAN /v1/models without key -> 401", r["status"] == 401,
               f"status={r['status']}")
        r = req(f"{lan}/v1/models", tok("wrong-token"))
        record("LAN /v1/models with wrong Bearer -> 401", r["status"] == 401,
               f"status={r['status']}")
        r = req(f"{lan}/v1/models", tok(api_key))
        record("LAN /v1/models with correct Bearer -> 200", r["status"] == 200,
               f"status={r['status']}")
        r = req(f"{lan}/v1/models", {**hdr, "X-API-Key": api_key})
        record("LAN /v1/models with correct X-API-Key -> 200", r["status"] == 200,
               f"status={r['status']}")
        r = req(f"{lan}/props")
        record("LAN /props without key -> 401 (model path protected)", r["status"] == 401,
               f"status={r['status']}")
        chat_body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                "temperature": 0, "max_tokens": 1}).encode()
        r = req(f"{lan}/v1/chat/completions", tok(api_key), timeout=120, data=chat_body)
        record("LAN POST /v1/chat/completions with correct key -> 200",
               r["status"] == 200, f"status={r['status']}")
    else:
        r = req(f"{lan}/v1/models")
        record("no-key server: LAN /v1/models still 200 (backward compatible)",
               r["status"] == 200, f"status={r['status']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/engine.exe")
    ap.add_argument("--port", type=int, default=7029)
    args = ap.parse_args()
    Path("build/logs").mkdir(parents=True, exist_ok=True)
    port = args.port

    # 1) keyed server
    srv = Server(args.binary, port, ["--api-key", TOKEN])
    try:
        if not wait_health(port):
            record("server startup (api-key set)", False, "health timeout")
            return 1
        log = server_log(srv)
        has_enabled = f"API key enabled ({len(TOKEN)} chars)" in log
        leaked = TOKEN in log
        record("startup log: API key enabled (N chars), key not printed",
               has_enabled and not leaked, f"enabled={has_enabled} leaked={leaked}")
        run_matrix(port, TOKEN)
    finally:
        stop(srv)

    # 2) require-auth-for-loopback
    srv = Server(args.binary, port + 1, ["--api-key", TOKEN, "--require-auth-for-loopback"])
    try:
        if not wait_health(port + 1):
            record("server startup (require-loopback)", False, "health timeout")
        else:
            run_matrix(port + 1, TOKEN, require_loopback=True)
    finally:
        stop(srv)

    # 3) no key = backward compatible + warning when binding non-loopback
    srv = Server(args.binary, port + 2, [])
    try:
        if not wait_health(port + 2):
            record("server startup (no key)", False, "health timeout")
        else:
            log = server_log(srv)
            record("startup log: API key disabled", "API key disabled" in log,
                   "disabled line present" if "API key disabled" in log else "missing")
            record("startup log: WARN for 0.0.0.0 without key",
                   "WARNING: listening on 0.0.0.0 without --api-key" in log,
                   "warning present" if "without --api-key" in log else "missing")
            run_matrix(port + 2, "")
    finally:
        stop(srv)

    failed = [r for r in RESULTS if not r["pass"]]
    Path("build/logs/api_key_probe.json").write_text(
        json.dumps({"token_len": len(TOKEN), "results": RESULTS}, ensure_ascii=False,
                   indent=2), encoding="utf-8")
    print(f"\nAPI KEY PROBE: {len(RESULTS) - len(failed)} passed, {len(failed)} failed")
    print("saved build/logs/api_key_probe.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
