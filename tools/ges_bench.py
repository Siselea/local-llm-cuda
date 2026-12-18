#!/usr/bin/env python3
"""GES A/B/C/D benchmark driver for the local-llm-cuda engine.

This tool only ORCHESTRATES runs, parses their logs, and writes a result bundle
(``results.json`` + ``report.md`` + per-run logs/configs).  It does not modify
the engine, does not drive the GPU directly, and does not claim any numbers by
itself: every number in the report comes from a captured run.

Variants (all host-routed, single-token decode, no CUDA graph):

  off          A  existing baseline            ges_mode=off
  performance  A' GES full-budget parity path  ges_mode=performance
  static       B  static allocation            ges_mode=balanced, ges_feedback=false
  dynamic      C  ms/layer feedback            ges_mode=balanced, ges_feedback=true
  energy       D  J/layer feedback + NVML      ges_mode=energy,   ges_feedback=true

Every invocation gets its own generated ``key = value`` config file (like the
existing ``build/ges_test/*.ini`` files).  ``deterministic`` defaults to
``off`` for the A/B matrix so that off and GES use the same down kernel
semantics; the report flags token mismatches instead of hiding them.

Typical usage (from the engine/ directory):

  python tools\\ges_bench.py ^
      --model D:\\models\\Huihui-Qwen3.6-35B-A3B-Q4_K_M.gguf ^
      --ids 1,2,3,4 --n 32 --repeats 5 --warmup 1 ^
      --out bench\\ges_2026-12-18_a

Only the Python standard library is used.  Safe to run with ``--dry-run`` to
inspect the commands / generated configs without launching the engine.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Variant definitions and regexes
# ---------------------------------------------------------------------------

VARIANT_ORDER = ["off", "performance", "static", "dynamic", "energy"]

VARIANT_DEFS = {
    "off": {
        "ges_mode": "off",
        "ges_feedback": "false",
        "ges_energy": "false",
        "label": "A  Existing Baseline (off)",
        "desc": "GES 关闭；host 路由融合 decode 基线",
    },
    "performance": {
        "ges_mode": "performance",
        "ges_feedback": "false",
        "ges_energy": "false",
        "label": "A' GES Performance (full budget)",
        "desc": "GES 内核满预算，等价性/内核开销对照；不经控制器",
    },
    "static": {
        "ges_mode": "balanced",
        "ges_feedback": "false",
        "ges_energy": "false",
        "label": "B  GES Static Allocation",
        "desc": "固定 policy 信用（默认 min(224, n×tiles)）；无反馈、无 NVML",
    },
    "dynamic": {
        "ges_mode": "balanced",
        "ges_feedback": "true",
        "ges_energy": "false",
        "label": "C  GES Dynamic Allocation",
        "desc": "Balanced + ms/layer 反馈；wave 对齐；无 NVML",
    },
    "energy": {
        "ges_mode": "energy",
        "ges_feedback": "true",
        "ges_energy": "true",
        "label": "D  GES Dynamic Allocation + Energy Feedback",
        "desc": "Energy + J/layer 反馈 + NVML 采样；NVML 不可用应回退并报告",
    },
}

TIME_RE = re.compile(
    r"\[time\] prefill ([\d.]+) ms, decode ([\d.]+) ms/token \(([\d.]+) tok/s\)"
)
GEN_RE = re.compile(r"^gen\s*:\s*(.*)$", re.M)
PROMPT_RE = re.compile(r"^prompt\s*:\s*(.*)$", re.M)
GES_MODE_RE = re.compile(r"^\[ges\] mode=.*$", re.M)
GES_REPORT_LINE_RE = re.compile(r"^\[ges\] report .*?\{", re.M)
LAYER_LINE_RE = re.compile(r"^\[ges\] layer\b", re.M)

# Lines that are worth surfacing in the report even though the engine succeeded.
WARN_WORDS = (
    "unavailable",
    "fallback",
    "fall back",
    "warn",
    "skip",
    "no allocation",
    "invalid",
    "unknown",
    "deterministic",
    "failed",
    "error",
)


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def _run_quiet(cmd, cwd=None, timeout=15):
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return p.stdout.strip() if p.stdout else ""
    except Exception:
        return ""


def _parse_extra(pairs):
    """--extra-config key=value (repeatable) -> dict[str,str]."""
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit("--extra-config expects KEY=VALUE, got: %r" % (item,))
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise SystemExit("--extra-config has an empty key: %r" % (item,))
        out[k] = v.strip()
    return out


def _build_config(args, variant: str, extra: dict, report_path: Path) -> str:
    d = dict(VARIANT_DEFS[variant])
    cfg = {
        "deterministic": args.deterministic,
        "dev_route": "false",   # GES only exists on the host-routed fused path
        "no_graph": "true",     # never capture GES under a CUDA graph
        "ges_mode": d["ges_mode"],
        "ges_feedback": d["ges_feedback"],
        "ges_energy": d["ges_energy"],
    }
    # Extra keys override the variant defaults (documented; shown in the report).
    cfg.update(extra)
    if "ges_report" not in cfg:
        cfg["ges_report"] = str(report_path)
    lines = [
        "# generated by engine/tools/ges_bench.py - do not edit by hand",
        "# variant=%s deterministic=%s" % (variant, args.deterministic),
    ]
    for k, v in cfg.items():
        lines.append("%s = %s" % (k, v))
    return "\n".join(lines) + "\n"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _extract_json_obj(line: str):
    """Text after the first '{' on a '[ges] report' line -> dict or None."""
    i = line.find("{")
    if i < 0:
        return None
    try:
        return json.loads(line[i:])
    except Exception:
        return None


def _parse_run(log_path: Path, report_path: Path):
    text = _read_text(log_path)
    info = {
        "prefill_ms": None,
        "decode_ms_per_token": None,
        "tok_per_s": None,
        "gen_tokens": None,
        "prompt_ids": None,
        "ges_mode_line": None,
        "ges_layer_log_lines": 0,
        "ges_report": None,
        "ges_report_from": None,
        "parse_errors": [],
        "warnings": [],
    }
    m = list(TIME_RE.finditer(text))
    if m:
        last = m[-1]
        info["prefill_ms"] = float(last.group(1))
        info["decode_ms_per_token"] = float(last.group(2))
        info["tok_per_s"] = float(last.group(3))
    g = GEN_RE.findall(text)
    if g:
        try:
            info["gen_tokens"] = [int(x) for x in g[-1].split()]
        except ValueError:
            info["parse_errors"].append("gen line is not all ints")
    pr = PROMPT_RE.findall(text)
    if pr:
        try:
            info["prompt_ids"] = [int(x) for x in pr[-1].split()]
        except ValueError:
            pass
    lines = text.splitlines()
    gm = [ln for ln in lines if ln.startswith("[ges] mode=")]
    if gm:
        info["ges_mode_line"] = gm[0]
    info["ges_layer_log_lines"] = sum(1 for ln in lines if LAYER_LINE_RE.match(ln))
    for ln in lines:
        if ln.startswith("[ges]") and ln.startswith("[ges] report"):
            continue
        if ln.startswith("[ges] layer"):
            continue
        low = ln.lower()
        if any(w in low for w in WARN_WORDS):
            info["warnings"].append(ln)
    # Report file is authoritative when present; otherwise try the '[ges] report' line.
    if report_path.is_file():
        try:
            info["ges_report"] = json.loads(_read_text(report_path))
            info["ges_report_from"] = "file"
        except Exception as exc:  # keep going; line fallback below
            info["parse_errors"].append("report file invalid JSON: %s" % (exc,))
    if info["ges_report"] is None:
        for ln in reversed(lines):
            if ln.startswith("[ges] report") and "{" in ln:
                obj = _extract_json_obj(ln)
                if obj is not None:
                    info["ges_report"] = obj
                    info["ges_report_from"] = "log"
                    break
    # Keep warnings present in the report (if the engine emits any), normalized.
    rep = info["ges_report"]
    if isinstance(rep, dict):
        for key in ("warnings", "fallback", "fallback_reason", "effective_mode",
                    "requested_mode", "mode"):
            if key in rep and key not in ("mode",):
                val = rep[key]
                if isinstance(val, list):
                    info["warnings"].extend("%s: %s" % (key, x) for x in val)
                elif val not in (None, "", False):
                    # Avoid flooding warnings for ordinary fields.
                    if key in ("fallback", "fallback_reason"):
                        info["warnings"].append("%s: %s" % (key, val))
    # De-dupe warnings, preserve order.
    seen = set()
    uniq = []
    for w in info["warnings"]:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    info["warnings"] = uniq
    return info


def _stats(values):
    xs = [float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(float(x))]
    out = {"n": len(xs)}
    if not xs:
        out.update({"mean": None, "median": None, "stdev": None, "min": None, "max": None, "cv_pct": None})
        return out
    mean = statistics.fmean(xs)
    med = statistics.median(xs)
    sd = statistics.stdev(xs) if len(xs) >= 2 else 0.0
    cv = (sd / mean * 100.0) if mean else None
    out.update({"mean": mean, "median": med, "stdev": sd, "min": min(xs), "max": max(xs), "cv_pct": cv})
    return out


def _fmt(v, digits=2, dash="n/a"):
    if v is None:
        return dash
    if isinstance(v, float):
        if not math.isfinite(v):
            return dash
        return ("%%.%df" % digits) % v
    return str(v)


def _git_info():
    info = {}
    head = _run_quiet(["git", "-C", str(ENGINE_DIR), "rev-parse", "HEAD"])
    if head:
        info["head"] = head
        status = _run_quiet(["git", "-C", str(ENGINE_DIR), "status", "--porcelain"])
        info["dirty"] = bool(status.strip())
        if status.strip():
            info["status_porcelain"] = status.splitlines()[:80]
    return info


def _gpu_info():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    q = _run_quiet(
        [
            exe,
            "--query-gpu=name,driver_version,power.limit,memory.total,memory.used",
            "--format=csv,noheader",
        ]
    )
    return q or None


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _write_report(out_dir: Path, meta: dict, records: list, aggregates: dict,
                  order_note: str, extra: dict, args, token_ref):
    lines = []
    ap = lines.append

    ap("# GES A/B/C/D 基准报告（自动生成骨架）")
    ap("")
    ap("- 生成时间：`%s`" % meta["created"])
    ap("- engine：`%s`" % meta["engine"])
    ap("- model：`%s`" % meta["model"])
    ap("- prompt ids：`%s`；`--n %d`（run 打印的 decode 为 `(n_gen-1)` 个 forward 的平均）"
       % (args.ids, args.n))
    ap("- repeats：%d（正式轮）；warmup：%d；run 顺序：%s" % (args.repeats, args.warmup, order_note))
    ap("- deterministic：`%s`；dev_route=false；no_graph=true；sleep_between=%ss"
       % (args.deterministic, args.sleep))
    if extra:
        ap("- 全局覆盖（`--extra-config`）：`%s`" % json.dumps(extra, ensure_ascii=False))
    ap("")
    ap("> 说明：本文件由 `engine/tools/ges_bench.py` 自动生成。自动数字只来自本轮日志/JSON；")
    ap("> “结论”“根因”“是否可宣称收益”等需要人工填写。任何 GES 自报的 `ms` / `energy_j` 只覆盖")
    ap("> GES 采样到的 MoE 层，不等于端到端延迟或整机能耗；端到端能耗需独立 GPU 采样（见第 6 节）。")
    ap("")

    ap("## 0. 环境与版本")
    ap("")
    ap("- python：%s；platform：%s" % (meta.get("python"), meta.get("platform")))
    git = meta.get("git") or {}
    if git.get("head"):
        ap("- git HEAD：`%s`（dirty=%s）" % (git.get("head"), git.get("dirty")))
    else:
        ap("- git HEAD：n/a")
    if meta.get("gpu"):
        ap("- nvidia-smi：")
        ap("")
        ap("```text")
        ap(meta["gpu"])
        ap("```")
    else:
        ap("- nvidia-smi：n/a")
    ap("")

    ap("## 1. 配置矩阵")
    ap("")
    ap("| 变体 | 含义 | ges_mode | ges_feedback | ges_energy | off 以外额外键 |")
    ap("|---|---|---|---|---|---|")
    for v in meta["variants"]:
        d = VARIANT_DEFS[v]
        ap("| `%s` | %s | %s | %s | %s | %s |" % (
            v, d["label"], d["ges_mode"], d["ges_feedback"], d["ges_energy"],
            ", ".join("%s=%s" % (k, val) for k, val in sorted(extra.items())) or "-",
        ))
    ap("")
    ap("注：`off` 是唯一不使用 GES 内核的变体；`performance` 使用 GES 满预算内核。")
    ap("`static`（B）不做反馈，因此不应有 event/sync/NVML 开销；C 用 ms/layer；D 用 J/layer 且需要 NVML。")
    ap("")

    ap("## 2. 解码性能（仅正式轮、有效运行）")
    ap("")
    ap("| 变体 | 有效 n | 中位数 ms/token | 均值 | 标准差 | CV% | min | max | 相对 off 中位数 | token 与 off 一致（通过/有效） |")
    ap("|---|---|---|---|---|---|---|---|---|---|")
    for v in meta["variants"]:
        a = aggregates["variants"].get(v, {})
        st = a.get("decode_ms_per_token") or {}
        rel = a.get("speedup_vs_off_median")
        rel_s = "-" if rel is None else ("%.3fx" % rel)
        ap("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            v,
            a.get("n_valid", 0),
            _fmt(st.get("median"), 3),
            _fmt(st.get("mean"), 3),
            _fmt(st.get("stdev"), 3),
            _fmt(st.get("cv_pct"), 2),
            _fmt(st.get("min"), 3),
            _fmt(st.get("max"), 3),
            rel_s,
            "%s/%s" % (a.get("tokens_match", 0), a.get("n_valid", 0)),
        ))
    ap("")
    ap("> CV% = 样本标准差 / 均值 × 100（本脚本默认 `statistics.stdev`，n=1 时为 0）。")
    ap("> “相对 off”= off 中位数 / 该变体中位数（>1 表示该变体更快）；n 小于计划轮数说明有运行失败/超时/解析失败，见第 3 节与 `results.json`。")
    ap("")

    ap("## 3. 每次运行明细")
    ap("")
    ap("| seq | 变体 | 阶段 | rep | ok | rc | decode ms/token | prefill ms | wall s | GES 层日志行 | report layers | 备注 |")
    ap("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        rep = r.get("ges_report") or {}
        layers = rep.get("layers") if isinstance(rep, dict) else None
        note = []
        if r.get("timed_out"):
            note.append("timeout")
        if not r.get("ok"):
            note.append("INVALID")
        if r.get("tokens_match_off") is False:
            note.append("tokens!=off")
        if r.get("phase") == "warmup":
            note.append("warmup")
        ap("| %s | `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r.get("seq"), r.get("variant"), r.get("phase"), r.get("repeat"),
            r.get("ok"), r.get("returncode"), _fmt(r.get("decode_ms_per_token"), 3),
            _fmt(r.get("prefill_ms"), 1), _fmt(r.get("wall_seconds"), 1),
            r.get("ges_layer_log_lines"), _fmt(layers, 0), "; ".join(note) or "-",
        ))
    ap("")
    ap("原始日志：`runs/`；每次运行独立 ini：`configs/`；GES JSON：`reports/`；完整记录：`results.json`。")
    ap("")

    ap("## 4. GES 自报统计（若有）")
    ap("")
    ap("| 变体 | 有 report 的有效正式轮 | 层数中位数 | 总 ms 中位数（GES 采样层） | gate/up ms 中位数 | down ms 中位数 | energy_j 中位数 | 最后 credit 范围 |")
    ap("|---|---|---|---|---|---|---|---|")
    for v in meta["variants"]:
        a = aggregates["variants"].get(v, {})
        g = a.get("ges_report", {})
        cr = g.get("last_credit_range")
        cr_s = "-" if not cr else "%s–%s" % (cr[0], cr[1])
        ap("| `%s` | %s | %s | %s | %s | %s | %s | %s |" % (
            v, g.get("runs_with_report", 0), _fmt(g.get("layers_median"), 1),
            _fmt(g.get("ms_median"), 2), _fmt(g.get("gate_up_ms_median"), 2),
            _fmt(g.get("down_ms_median"), 2), _fmt(g.get("energy_j_median"), 2), cr_s,
        ))
    ap("")
    ap("> `ms` / `gate_up_ms` / `down_ms` 是 GES 内核事件的分段和（可能含计时开销）；`energy_j` 只来自")
    ap("> GES 的 NVML 采样窗口。它们不能替代端到端测量，也不能把 GES 的“省电”直接外推到整机。")
    ap("")

    ap("## 5. 正确性、覆盖与警告")
    ap("")
    ap("自动检查：")
    ap("")
    off_valid = [r for r in records if r.get("phase") == "measure" and r.get("variant") == "off" and r.get("ok")]
    ap("- `off` 正式轮有效数：%d；off 自身生成的 token 是否各轮一致：%s" % (
        len(off_valid),
        "是" if len({tuple(r.get("gen_tokens") or []) for r in off_valid}) <= 1 and off_valid else "否/无法判断",
    ))
    if token_ref is None:
        ap("- 未找到可用的 `off` 生成序列作参照（见第 3 节错误）。")
    else:
        ap("- token 参照：来自首轮有效 `off`，共 %d 个 token。" % len(token_ref))
    for v in meta["variants"]:
        if v == "off":
            continue
        valid = [r for r in records if r.get("phase") == "measure" and r.get("variant") == v and r.get("ok")]
        with_report = [r for r in valid if isinstance(r.get("ges_report"), dict) and (r["ges_report"].get("layers") or 0) > 0]
        ap("- `%s`：有效 %d 次；有 GES report 且 layers>0：%d 次；token 与 off 一致：%d/%d。" % (
            v, len(valid), len(with_report),
            sum(1 for r in valid if r.get("tokens_match_off")),
            len(valid),
        ))
    ap("")
    ap("提取到的 `[ges]` 警告/回退行（去重，来自全部运行）：")
    ap("")
    allw = []
    for r in records:
        for w in r.get("warnings") or []:
            if w not in allw:
                allw.append(w)
    if allw:
        for w in allw:
            ap("- `%s`" % w)
    else:
        ap("- （无）")
    ap("")
    ap("需人工确认：")
    ap("")
    ap("- [ ] 各变体的 `[ges]` 覆盖率（report layers 是否覆盖了预期的整层 GPU MoE 层数）满足计划；")
    ap("- [ ] `--ges-mode` 非 off 的运行确实进入 GES（report layers>0），而不是静默走基线；")
    ap("- [ ] 生成 token 是否与基线一致；注意 `deterministic=off` 下 down 的 atomic 顺序不保证逐位一致，")
    ap("      严格正确性应另用 `--deterministic on` 对拍（此时 WIP 可能因 det down 完全跳过 GES，见日志）；")
    ap("- [ ] NVML 缺失/`ges_energy=false` 时 Energy 是否明确回退为 effective=balanced 且记录原因；")
    ap("- [ ] 是否检查了 CUDA Graph/device-route/prefill 路径未被 GES 影响（本脚本默认 host 路由、no_graph）。")
    ap("")

    ap("## 6. 端到端功耗/能量（待独立填填）")
    ap("")
    ap("- [ ] 用外部 GPU 采样（例如现有 `tools/util_bin/measure_utilization` + `analyze.py` 时间线）")
    ap("      在相同 decode 窗口测功率/能量；记录采样间隔、窗口边界、环境温度、是否受桌面上其他 GPU 任务影响。")
    ap("- [ ] 端到端时间由 `[time] prefill ... decode ... ms/token` 给出；GES 自报的 `energy_j` 单独列，不混用。")
    ap("")
    ap("| 变体 | GPU 采样平均功率 W | GPU 采样能量 J | 窗口 | 备注 |")
    ap("|---|---|---|---|---|")
    ap("| | | | | |")
    ap("")

    ap("## 7. 结论（人工填写）")
    ap("")
    ap("- 模型/量化/placement/host 路由与层覆盖：")
    ap("- 正确性：")
    ap("- 延迟（中位数 ± 波动，相对 off）：")
    ap("- 功耗/能量：")
    ap("- 是否可宣称收益，以及适用条件（不能外推到 prefill / device-route / 图 / 多 token）：")
    ap("")
    ap("## 8. 已知局限（任何结论都要带上）")
    ap("")
    ap("- 本脚本每个 run 是独立进程：模型加载/placement 可能每次略有差异，`[time]` 只覆盖 prefill 与 decode；")
    ap("  placement 决策、GPU 层数、KV 类型、prefill 长度请从日志/报告中核对后再比较。")
    ap("- 只跑 `run`（贪心 decode），不覆盖 `serve`；N=32 的 token 数少，解码后期的热/频漂移估不到。")
    ap("- `deterministic=off` 时 down 原子归约顺序可能变化，token 不一致不等于数值错误；")
    ap("  WIP 的 det 路径对 GES 的兼容性在变化中，必须对照日志而非假设。")
    ap("- 默认 `dev_route=true` 会让 host `all_idx` 为空、GES 不进入；本脚本在生成的 ini 里固定 `dev_route=false`。")
    ap("- GES 的 Energy 模式在 WIP 里曾出现“NVML 不可用仍报 energy 并静默用 ms 反馈”的行为；")
    ap("  以报告/ warning 为准，不要直接相信 `mode` 字段。")
    ap("- `scripts` 不替代 CUDA Graph capture 期安全检查、不分析 kernel 级时间线；GPU 采样需另做。")
    ap("")

    ap("## 9. 复现命令")
    ap("")
    ap("```powershell")
    ap("cd %s" % meta.get("engine_dir", ""))
    ap("python tools\\ges_bench.py --model \"%s\" --ids %s --n %d --repeats %d --warmup %d --out \"%s\""
       % (meta["model"], args.ids, args.n, args.repeats, args.warmup, out_dir))
    ap("```")
    ap("")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="GES A/B/C/D benchmark driver (stdlib only; does not modify the engine).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--engine", default=str(ENGINE_DIR / "build" / "engine.exe"),
                    help="engine executable (default: <engine>/build/engine.exe)")
    ap.add_argument("--model", required=True, help="GGUF model path passed to `engine run`")
    ap.add_argument("--ids", default="1,2,3,4", help="prompt token ids, e.g. 1,2,3,4")
    ap.add_argument("--n", type=int, default=32, help="run --n (generated tokens); default 32")
    ap.add_argument("--repeats", type=int, default=3, help="measured repeats per variant (default 3; use >=5 for real numbers)")
    ap.add_argument("--warmup", type=int, default=1, help="warmup rounds per variant (default 1; 0 to disable)")
    ap.add_argument("--variants", default=",".join(VARIANT_ORDER),
                    help="comma list from: %s" % ",".join(VARIANT_ORDER))
    ap.add_argument("--deterministic", default="off",
                    help="value written to config `deterministic` (default off, so off and GES use the same down semantics)")
    ap.add_argument("--extra-config", action="append", default=[],
                    help="extra config KEY=VALUE appended (overrides variant defaults), repeatable")
    ap.add_argument("--out", default=None,
                    help="output directory (default: <engine>/bench/ges_<timestamp>)")
    ap.add_argument("--cwd", default=str(ENGINE_DIR), help="working directory for engine runs (default: engine dir)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-run timeout in seconds (default 1800)")
    ap.add_argument("--sleep", type=float, default=0.5, help="sleep seconds between runs (default 0.5)")
    ap.add_argument("--tag", default="", help="free-form label saved in meta/report")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and generated configs; run nothing")
    ap.add_argument("--no-report-file", action="store_true", help="(debug) skip writing report.md")
    args = ap.parse_args(argv)

    # --- validate variants -------------------------------------------------
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANT_DEFS]
    if bad:
        raise SystemExit("unknown variant(s) %s; choose from %s" % (bad, list(VARIANT_DEFS)))
    if not variants:
        raise SystemExit("no variants selected")
    if args.repeats < 0 or args.warmup < 0:
        raise SystemExit("--repeats/--warmup must be >= 0")
    if args.repeats == 0:
        raise SystemExit("--repeats must be >= 1")
    try:
        prompt_ids = [int(x) for x in args.ids.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit("--ids expects comma-separated integers")
    if not prompt_ids:
        raise SystemExit("--ids is empty")
    extra = _parse_extra(args.extra_config)

    engine = Path(args.engine).expanduser().resolve()
    model = Path(args.model).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve() if args.out else (
        ENGINE_DIR / "bench" / ("ges_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    cwd = Path(args.cwd).expanduser().resolve()

    # --- build run plan ----------------------------------------------------
    # Warmup rounds first (fixed order); measured rounds rotate the variant order
    # by repeat index so no variant is always first/last (drift mitigation).
    plan = []  # (phase, repeat, variant)
    for w in range(args.warmup):
        for v in variants:
            plan.append(("warmup", w, v))
    for rep in range(args.repeats):
        rot = rep % len(variants)
        order = variants[rot:] + variants[:rot]
        for v in order:
            plan.append(("measure", rep, v))
    order_note = "warmup 先固定顺序；正式轮按 repeat 轮转（%s）" % ("/".join(variants),)

    if args.dry_run:
        print("[dry-run] engine: %s" % engine)
        print("[dry-run] model : %s" % model)
        print("[dry-run] out   : %s" % out_dir)
        print("[dry-run] variants=%s repeats=%d warmup=%d n=%d ids=%s deterministic=%s"
              % (variants, args.repeats, args.warmup, args.n, args.ids, args.deterministic))
        if extra:
            print("[dry-run] extra-config: %s" % json.dumps(extra, ensure_ascii=False))
        print("[dry-run] run order (%d runs):" % len(plan))
        for i, (phase, rep, v) in enumerate(plan):
            name = "%s_%s%02d" % (v, phase, rep)
            ini = out_dir / "configs" / (name + ".ini")
            rpt = out_dir / "reports" / (name + ".json")
            print("  %2d. %-7s %-4s %-11s ini=%s" % (i + 1, phase, rep, v, ini.name))
            if i < len(variants):
                cfg_text = _build_config(args, v, extra, rpt)
                for ln in cfg_text.splitlines():
                    print("        " + ln)
        print("[dry-run] no files written, no engine launched")
        return 0

    # --- validate environment for a real run ------------------------------
    if not engine.is_file():
        raise SystemExit("engine executable not found: %s" % engine)
    if not model.is_file():
        raise SystemExit("model file not found: %s" % model)
    if not cwd.is_dir():
        raise SystemExit("cwd not found: %s" % cwd)

    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("configs", "reports", "runs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    meta = {
        "created": _now(),
        "tool": "engine/tools/ges_bench.py",
        "tag": args.tag,
        "engine": str(engine),
        "engine_dir": str(ENGINE_DIR),
        "model": str(model),
        "model_size_bytes": model.stat().st_size,
        "cwd": str(cwd),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git": _git_info(),
        "gpu": _gpu_info(),
        "variants": variants,
        "args": {
            "ids": args.ids, "n": args.n, "repeats": args.repeats, "warmup": args.warmup,
            "variants": variants, "deterministic": args.deterministic,
            "extra_config": extra, "timeout": args.timeout, "sleep": args.sleep,
        },
        "run_order": [{"phase": p, "repeat": r, "variant": v} for (p, r, v) in plan],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    records = []
    results_path = out_dir / "results.json"

    def save_results():
        doc = {
            "meta": meta,
            "records": records,
            "aggregates": _aggregate(meta, records, variants),
        }
        results_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[ges_bench] out=%s" % out_dir)
    print("[ges_bench] plan: %d runs (%d warmup + %d measured), variants=%s"
          % (len(plan), args.warmup * len(variants), args.repeats * len(variants), ",".join(variants)))

    for seq, (phase, rep, v) in enumerate(plan):
        stem = "%s_%s%02d" % (v, phase, rep)
        ini = out_dir / "configs" / (stem + ".ini")
        log = out_dir / "runs" / (stem + ".log")
        rpt = out_dir / "reports" / (stem + ".json")
        # A fresh report path each run; stale files from an old out dir do not leak.
        if rpt.exists():
            rpt.unlink()
        ini.write_text(_build_config(args, v, extra, rpt), encoding="utf-8")

        cmd = [
            str(engine), "run", str(model),
            "--config", str(ini),
            "--ids", args.ids,
            "--n", str(args.n),
        ]
        rec = {
            "seq": seq, "variant": v, "phase": phase, "repeat": rep,
            "ok": False, "returncode": None, "timed_out": False,
            "wall_seconds": None, "prefill_ms": None, "decode_ms_per_token": None,
            "tok_per_s": None, "gen_tokens": None, "prompt_ids": None,
            "ges_layer_log_lines": 0, "ges_report": None, "ges_report_from": None,
            "warnings": [], "parse_errors": [],
            "ini": str(ini.relative_to(out_dir)), "log": str(log.relative_to(out_dir)),
            "report": str(rpt.relative_to(out_dir)),
            "command": cmd,
            "started": _now(),
        }
        t0 = time.monotonic()
        timed_out = False
        rc = None
        try:
            with open(log, "wb") as lf:
                cp = subprocess.run(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT,
                                    timeout=args.timeout)
            rc = cp.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
        except Exception as exc:
            rec["parse_errors"].append("launch failed: %r" % (exc,))
        rec["wall_seconds"] = round(time.monotonic() - t0, 3)
        rec["returncode"] = rc
        rec["timed_out"] = timed_out
        if timed_out:
            rec["parse_errors"].append("timeout after %ss" % args.timeout)

        parsed = _parse_run(log, rpt)
        for k in ("prefill_ms", "decode_ms_per_token", "tok_per_s", "gen_tokens", "prompt_ids",
                  "ges_layer_log_lines", "ges_report", "ges_report_from", "warnings", "parse_errors"):
            rec[k] = parsed[k]
        rec["ok"] = bool(rc == 0 and not timed_out and rec["decode_ms_per_token"] is not None)
        records.append(rec)
        save_results()

        extra_note = ""
        if rec["decode_ms_per_token"] is not None:
            extra_note = " %.3f ms/token, %.1f tok/s" % (rec["decode_ms_per_token"], rec["tok_per_s"] or 0.0)
        print("[ges_bench] %2d/%d %-11s %-4s rep=%d rc=%s%s%s"
              % (seq + 1, len(plan), v, phase, rep, rc, extra_note,
                 "" if rec["ok"] else "  <-- INVALID"), flush=True)
        if args.sleep > 0 and seq + 1 < len(plan):
            time.sleep(args.sleep)

    # --- finalize ----------------------------------------------------------
    agg = _aggregate(meta, records, variants)
    # Reference token sequence for comparisons: first valid measured off run.
    token_ref = None
    for r in records:
        if r["phase"] == "measure" and r["variant"] == "off" and r["ok"] and r["gen_tokens"]:
            token_ref = r["gen_tokens"]
            break
    for r in records:
        r["tokens_match_off"] = (
            (r["gen_tokens"] == token_ref) if (token_ref is not None and r["gen_tokens"]) else None
        )
    agg = _aggregate(meta, records, variants)
    save_results()

    # CSV of the same run-level fields for spreadsheets.
    csv_fields = ["seq", "variant", "phase", "repeat", "ok", "returncode", "timed_out", "wall_seconds",
                  "prefill_ms", "decode_ms_per_token", "tok_per_s", "tokens_match_off",
                  "ges_layer_log_lines", "ges_report_layers", "ges_report_ms", "ges_report_energy_j",
                  "report", "log"]
    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            rep = r.get("ges_report") if isinstance(r.get("ges_report"), dict) else {}
            w.writerow({
                "seq": r["seq"], "variant": r["variant"], "phase": r["phase"], "repeat": r["repeat"],
                "ok": r["ok"], "returncode": r["returncode"], "timed_out": r["timed_out"],
                "wall_seconds": r["wall_seconds"], "prefill_ms": r["prefill_ms"],
                "decode_ms_per_token": r["decode_ms_per_token"], "tok_per_s": r["tok_per_s"],
                "tokens_match_off": r.get("tokens_match_off"),
                "ges_layer_log_lines": r["ges_layer_log_lines"],
                "ges_report_layers": rep.get("layers"), "ges_report_ms": rep.get("ms"),
                "ges_report_energy_j": (rep.get("energy") or {}).get("energy_j"),
                "report": r["report"], "log": r["log"],
            })

    if not args.no_report_file:
        _write_report(out_dir, meta, records, agg, order_note, extra, args, token_ref)

    print("[ges_bench] done: %s" % out_dir)
    print("[ges_bench] files: results.json, runs.csv, meta.json, report.md, configs/, reports/, runs/")
    for v in variants:
        a = agg["variants"].get(v, {})
        st = a.get("decode_ms_per_token") or {}
        print("  %-11s valid=%d/%d  median=%s ms/token  token_match=%s"
              % (v, a.get("n_valid", 0), a.get("n_planned", 0), _fmt(st.get("median"), 3),
                 "%s/%s" % (a.get("tokens_match", 0), a.get("n_valid", 0))))
    return 0


def _aggregate(meta, records, variants):
    """Recompute all summary fields from records (pure; called after each run)."""
    out = {"variants": {}}
    measured = [r for r in records if r["phase"] == "measure"]
    for v in variants:
        valid = [r for r in measured if r["variant"] == v and r["ok"]]
        planned = sum(1 for r in measured if r["variant"] == v)
        st = _stats([r["decode_ms_per_token"] for r in valid])
        g = {
            "n_planned": planned,
            "n_valid": len(valid),
            "decode_ms_per_token": st,
            "prefill_ms": _stats([r["prefill_ms"] for r in valid]),
            "tok_per_s": _stats([r["tok_per_s"] for r in valid]),
            "tokens_match": sum(1 for r in valid if r.get("tokens_match_off")),
            "runs_with_report": 0,
            "layers_median": None,
            "ms_median": None,
            "gate_up_ms_median": None,
            "down_ms_median": None,
            "energy_j_median": None,
            "last_credit_range": None,
        }
        reps = [r["ges_report"] for r in valid if isinstance(r.get("ges_report"), dict)]
        reps = [x for x in reps if x]
        g["runs_with_report"] = len(reps)
        if reps:
            g["layers_median"] = _median_of(reps, "layers")
            g["ms_median"] = _median_of(reps, "ms")
            g["gate_up_ms_median"] = _median_of(reps, "gate_up_ms")
            g["down_ms_median"] = _median_of(reps, "down_ms")
            g["energy_j_median"] = _median_of([(x.get("energy") or {}) for x in reps], "energy_j")
            credits = [x.get("last_credit") for x in reps if isinstance(x.get("last_credit"), (int, float))]
            if credits:
                g["last_credit_range"] = [min(credits), max(credits)]
        out["variants"][v] = g

    # Speedup vs off, based on medians (only if both sides have valid samples).
    off = out["variants"].get("off", {}).get("decode_ms_per_token") or {}
    off_med = off.get("median")
    for v in variants:
        g = out["variants"][v]
        med = (g.get("decode_ms_per_token") or {}).get("median")
        g["speedup_vs_off_median"] = (
            (off_med / med) if (off_med and med) else None
        )
        g["delta_vs_off_pct"] = (
            ((med / off_med) - 1.0) * 100.0 if (off_med and med) else None
        )
    out["generated"] = _now()
    return out


def _median_of(items, key):
    xs = []
    for it in items:
        if isinstance(it, dict):
            x = it.get(key)
            if isinstance(x, (int, float)) and math.isfinite(float(x)):
                xs.append(float(x))
    return statistics.median(xs) if xs else None


if __name__ == "__main__":
    sys.exit(main())
