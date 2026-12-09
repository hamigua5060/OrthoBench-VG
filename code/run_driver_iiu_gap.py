#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
扰动臂与重复采样的总驱动（2026-10-14 运行）：
  idea1: 4+1 臂 × 7 模型（18,200 调用）
  idea5: qwen3-vl-flash + glm-4.6v × T3T6-rep × K=3（先 100 条 pilot 过闸再全量）
特性：断点续跑（按列检查非错误记录数）、逐列审计、闸门（解析率/截断/费用外推）、
      结束自动跑 make_iiu/make_gap/osr 分析。日志: records/_driver_iiu_gap.log
用法: python run_driver_iiu_gap.py
"""
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
import paths
RUNS = paths.RUNS
LOGP = RUNS / "_driver_iiu_gap.log"

# (vendor, model, extra_args, timeout_s, cost_cap_该列全量外推上限)
# 2026-10-14 13:51 实测: qwen3-vl-flash 已被 dashscope 下线(Model not exist)，缺席本轮并在结果中如实报告
COLUMNS = [
    ("deepseek", "deepseek-flash", [], 3 * 3600, 8),          # 先跑, 赶 14:00 前平价窗口
    ("zhipu", "glm-4.6v", [], 3 * 3600, 8),
    ("qianfan", "ernie-4.5-turbo-vl", [], 3 * 3600, 12),
    ("dashscope", "qwen3-vl-plus", [], 3 * 3600, 14),
    ("ling", "ling-3.0-flash-vl", [], 4 * 3600, 999),             # 免费, 同上
    ("zhipu", "glm-4.6v-flash", ["--rpm", "30"], 6 * 3600, 999),  # 免费, 拥堵限速, 999=跳过费用闸
]
# idea5 模型对: 原 qwen3-vl-flash 已下线 -> 换 qwen3-vl-plus（保持 qwen 家族）
GAP_PAIRS = (("dashscope", "qwen3-vl-plus", 18), ("zhipu", "glm-4.6v", 10))
ARMS = {"S1-occlude-lesion": 200, "S1-occlude-random": 200, "S2-textonly": 1200,
        "S4-grid": 200, "S3-P2-mcq": 800}
PRICE = {"dashscope": (0.15, 1.5), "zhipu": (1.0, 3.0), "qianfan": (3.0, 9.0),
         "deepseek": (1.0, 4.0), "ling": (0.0, 0.0)}  # 元/百万token(与 audit_run.py 一致)


def log(msg: str):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOGP.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model)


def ok_count(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            n += int(not r.get("error"))
        except Exception:  # noqa: BLE001
            pass
    return n


def gates(path: Path, vendor: str, total: int, cap: float, arm: str):
    """返回阻断原因或 None。解析率>5% 仅在扰动臂视为预期内退化(<=20%)放行。"""
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    ok = [r for r in recs if not r.get("error")]
    if not ok:
        return "无成功记录"
    pf = sum(1 for r in ok if not r.get("parse_ok")) / len(ok)
    tr = sum(1 for r in ok if r.get("finish_reason") == "length") / len(ok)
    tin = sum(r.get("usage_prompt_tokens") or 0 for r in ok)
    tout = sum(r.get("usage_completion_tokens") or 0 for r in ok)
    pin, pout = PRICE.get(vendor, (None, None))
    proj = (tin / len(ok) * total * pin + tout / len(ok) * total * pout) / 1e6 if pin is not None else 0
    log(f"    闸门: n_ok={len(ok)}/{total} 解析失败率={pf:.1%} 截断率={tr:.1%} 费用外推≈¥{proj:.1f} (cap ¥{cap})")
    if tr > 0.10:
        return f"截断率 {tr:.1%} > 10%"
    # 免费列(glm-4.6v-flash/ling)无真实费用，外推用的是付费单价，跳过费用闸
    if cap < 900 and proj > cap:
        return f"费用外推 ¥{proj:.1f} > 上限 ¥{cap}"
    # 无图臂(S2)的解析失败=模型拒答"无图不可答"，是测量对象本身而非协议故障，放宽到 80%
    pf_cap = 0.80 if arm == "S2-textonly" else 0.20
    if pf > pf_cap:
        return f"解析失败率 {pf:.1%} > {pf_cap:.0%}"
    if pf > 0.05:
        log(f"    注意: 解析失败率 {pf:.1%} > 5%（{arm} 臂预期内退化/拒答，放行）")
    return None


def run_eval(subset, vendor, model, extra, timeout, tag=None, elicit=False, max_items=None) -> int:
    cmd = [sys.executable, "eval_v3.py", "--subset", subset, "--vendor", vendor,
           "--model", model, "--no-thinking"] + list(extra)
    if tag:
        cmd += ["--run-tag", tag]
    if elicit:
        cmd += ["--elicit-confidence"]
    if max_items:
        cmd += ["--max-items", str(max_items)]
    log(f"  RUN: {' '.join(cmd)}")
    try:
        p = subprocess.run(cmd, cwd=str(HERE), timeout=timeout, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", shell=False)
        (RUNS / f"_driver_{subset}_{slug(model)}{'' if not tag else '-' + tag}.out").write_text(
            (p.stdout or "")[-4000:] + "\n---stderr---\n" + (p.stderr or "")[-2000:], encoding="utf-8")
        return p.returncode
    except subprocess.TimeoutExpired:
        log(f"    超时({timeout}s)，跳到下一列（断点续跑可补）")
        return 124


def records_path(model, subset, tag=None):
    return RUNS / slug(model) / "records" / f"{subset}-base{'-' + tag if tag else ''}.jsonl"


def abort(reason):
    log(f"!! 驱动中止: {reason}（人工检查后重跑本脚本可断点续跑）")
    (RUNS / "_driver_ABORT.marker").write_text(reason, encoding="utf-8")
    sys.exit(2)


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    RUNS.mkdir(exist_ok=True)
    marker = RUNS / "_driver_ABORT.marker"
    if marker.exists():
        abort("存在未处理的 ABORT marker，请先处理: " + marker.read_text(encoding="utf-8")[:200])
    log("=" * 60)
    log("总驱动启动: idea1(5 臂 × 7 模型) + idea5(2 模型 × T3T6-rep × K=3)")

    # ---------- idea1 ----------
    for arm, n_arm in ARMS.items():
        for vendor, model, extra, tmo, cap in COLUMNS:
            rp = records_path(model, arm)
            done = ok_count(rp)
            if done >= n_arm:
                log(f"[idea1] {arm} × {model}: 已完成 {done}/{n_arm}，跳过")
                continue
            log(f"[idea1] {arm} × {model} (vendor {vendor}): {done}/{n_arm} -> 续跑")
            run_eval(arm, vendor, model, extra, tmo)
            done = ok_count(rp)
            reason = gates(rp, vendor, n_arm, cap, arm)
            if reason:
                abort(f"{arm} × {model}: {reason}")
            log(f"[idea1] {arm} × {model}: 完成 {done}/{n_arm}")

    # ---------- idea5: pilot ----------
    for tag in ("run1", "run2", "run3"):
        for vendor, model, _cap in GAP_PAIRS:
            rp = records_path(model, "T3T6-rep", tag)
            done = ok_count(rp)
            if done >= 100:
                log(f"[idea5-pilot] {model} {tag}: 已有 {done}，跳过")
                continue
            log(f"[idea5-pilot] {model} {tag}: 100 条")
            run_eval("T3T6-rep", vendor, model, [], 3600, tag=tag, elicit=True, max_items=100)
    # pilot 闸门：置信度提取率
    for _vendor, model, _cap in GAP_PAIRS:
        for tag in ("run1", "run2", "run3"):
            rp = records_path(model, "T3T6-rep", tag)
            recs = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
            ok = [r for r in recs if not r.get("error")]
            if not ok:
                abort(f"idea5 pilot {model} {tag}: 无成功记录")
            crate = sum(1 for r in ok if r.get("self_confidence") is not None) / len(ok)
            log(f"[idea5-pilot] {model} {tag}: 置信度提取率 {crate:.0%} ({len(ok)} 条)")
            if crate < 0.80:
                abort(f"idea5 pilot {model} {tag}: 置信度提取率 {crate:.0%} < 80%，诱导协议需检查")

    # ---------- idea5: 全量 ----------
    for tag in ("run1", "run2", "run3"):
        for vendor, model, cap in GAP_PAIRS:
            rp = records_path(model, "T3T6-rep", tag)
            done = ok_count(rp)
            if done >= 1350:
                log(f"[idea5] {model} {tag}: 已完成，跳过")
                continue
            log(f"[idea5] {model} {tag}: {done}/1350 -> 全量")
            run_eval("T3T6-rep", vendor, model, [], 3 * 3600, tag=tag, elicit=True)
            done = ok_count(rp)
            reason = gates(rp, vendor, 1350, cap, "T3T6-rep")
            if reason:
                abort(f"idea5 {model} {tag}: {reason}")
            log(f"[idea5] {model} {tag}: 完成 {done}/1350")

    # ---------- 分析 ----------
    log("[分析] make_iiu --all / make_gap ×2 / osr ×7")
    analyses = [
        [sys.executable, "make_iiu.py", "--all"],
        [sys.executable, "make_gap.py", "--model", "qwen3-vl-plus", "--subset", "T3T6-rep", "--tags", "run1,run2,run3"],
        [sys.executable, "make_gap.py", "--model", "glm-4.6v", "--subset", "T3T6-rep", "--tags", "run1,run2,run3"],
    ]
    for m in ("deepseek-flash", "glm-4.6v", "ernie-4.5-turbo-vl", "qwen3-vl-plus",
              "glm-4.6v-flash", "ling-3.0-flash-vl"):
        analyses.append([sys.executable, "stats_v3.py", "osr",
                         "--lesion", str(records_path(m, "S1-occlude-lesion")),
                         "--random", str(records_path(m, "S1-occlude-random")),
                         "--s0", str(RUNS / m / "records" / "OrthoBench-VG-lite-base.jsonl")])
    for cmd in analyses:
        subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", shell=False)
    log("全部完成 ✓ 结果在 derived/stats/（iiu_summary.md, gap_*.json, osr.json）")


if __name__ == "__main__":
    main()
