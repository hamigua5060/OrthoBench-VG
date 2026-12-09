#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Driver for the perturbation arms and repeat sampling (run on 2026-10-14):
  perturbation: 4+1 arms × 7 models (18,200 calls)
  repeat sampling: qwen3-vl-flash + glm-4.6v × T3T6-rep × K=3 (a 100-item pilot must pass the gate before the full run)
Features: resumable (counts non-error records per column), per-column audit, gates (parse rate / truncation / projected cost),
      and the make_iiu / make_gap / osr analyses at the end. Log: records/_driver_iiu_gap.log
Usage: python run_driver_iiu_gap.py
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

# (vendor, model, extra_args, timeout_s, cost_cap = cap on the projected cost of the full column)
# checked 2026-10-14 13:51: qwen3-vl-flash had been retired by DashScope ("Model not exist"); it is absent from these runs, as reported in the paper
COLUMNS = [
    ("deepseek", "deepseek-flash", [], 3 * 3600, 8),          # runs first, inside the off-peak price window before 14:00
    ("zhipu", "glm-4.6v", [], 3 * 3600, 8),
    ("qianfan", "ernie-4.5-turbo-vl", [], 3 * 3600, 12),
    ("dashscope", "qwen3-vl-plus", [], 3 * 3600, 14),
    ("ling", "ling-3.0-flash-vl", [], 4 * 3600, 999),             # free, as above
    ("zhipu", "glm-4.6v-flash", ["--rpm", "30"], 6 * 3600, 999),  # free, rate-limited when busy; 999 = skip the cost gate
]
# repeat-sampling pair: qwen3-vl-flash was retired -> qwen3-vl-plus (same qwen family)
GAP_PAIRS = (("dashscope", "qwen3-vl-plus", 18), ("zhipu", "glm-4.6v", 10))
ARMS = {"S1-occlude-lesion": 200, "S1-occlude-random": 200, "S2-textonly": 1200,
        "S4-grid": 200, "S3-P2-mcq": 800}
PRICE = {"dashscope": (0.15, 1.5), "zhipu": (1.0, 3.0), "qianfan": (3.0, 9.0),
         "deepseek": (1.0, 4.0), "ling": (0.0, 0.0)}  # CNY per million tokens (as in audit_run.py)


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
    """Return the reason to stop, or None. A parse-failure rate >5% passes only on perturbation arms, as expected degradation (<=20%)."""
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    ok = [r for r in recs if not r.get("error")]
    if not ok:
        return "no successful records"
    pf = sum(1 for r in ok if not r.get("parse_ok")) / len(ok)
    tr = sum(1 for r in ok if r.get("finish_reason") == "length") / len(ok)
    tin = sum(r.get("usage_prompt_tokens") or 0 for r in ok)
    tout = sum(r.get("usage_completion_tokens") or 0 for r in ok)
    pin, pout = PRICE.get(vendor, (None, None))
    proj = (tin / len(ok) * total * pin + tout / len(ok) * total * pout) / 1e6 if pin is not None else 0
    log(f"    gate: n_ok={len(ok)}/{total} parse-failure rate={pf:.1%} truncation rate={tr:.1%} projected cost≈¥{proj:.1f} (cap ¥{cap})")
    if tr > 0.10:
        return f"truncation rate {tr:.1%} > 10%"
    # free columns (glm-4.6v-flash / ling) cost nothing; the projection uses paid prices, so the cost gate is skipped
    if cap < 900 and proj > cap:
        return f"projected cost ¥{proj:.1f} > cap ¥{cap}"
    # on the no-image arm (S2) a parse failure means the model declined to answer without an image; that is what is being measured, not a protocol fault, so the cap is 80%
    pf_cap = 0.80 if arm == "S2-textonly" else 0.20
    if pf > pf_cap:
        return f"parse-failure rate {pf:.1%} > {pf_cap:.0%}"
    if pf > 0.05:
        log(f"    note: parse-failure rate {pf:.1%} > 5% (expected degradation / refusals on the {arm} arm, passed)")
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
        log(f"    timeout ({timeout}s), moving to the next column (resume to complete)")
        return 124


def records_path(model, subset, tag=None):
    return RUNS / slug(model) / "records" / f"{subset}-base{'-' + tag if tag else ''}.jsonl"


def abort(reason):
    log(f"!! driver stopped: {reason} (check manually, then rerun this script to resume)")
    (RUNS / "_driver_ABORT.marker").write_text(reason, encoding="utf-8")
    sys.exit(2)


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    RUNS.mkdir(exist_ok=True)
    marker = RUNS / "_driver_ABORT.marker"
    if marker.exists():
        abort("an unresolved ABORT marker exists, resolve it first: " + marker.read_text(encoding="utf-8")[:200])
    log("=" * 60)
    log("driver started: perturbation (5 arms × 7 models) + repeat sampling (2 models × T3T6-rep × K=3)")

    # ---------- perturbation arms ----------
    for arm, n_arm in ARMS.items():
        for vendor, model, extra, tmo, cap in COLUMNS:
            rp = records_path(model, arm)
            done = ok_count(rp)
            if done >= n_arm:
                log(f"[perturb] {arm} × {model}: {done}/{n_arm} already done, skipping")
                continue
            log(f"[perturb] {arm} × {model} (vendor {vendor}): {done}/{n_arm} -> resuming")
            run_eval(arm, vendor, model, extra, tmo)
            done = ok_count(rp)
            reason = gates(rp, vendor, n_arm, cap, arm)
            if reason:
                abort(f"{arm} × {model}: {reason}")
            log(f"[perturb] {arm} × {model}: done {done}/{n_arm}")

    # ---------- repeat sampling: pilot ----------
    for tag in ("run1", "run2", "run3"):
        for vendor, model, _cap in GAP_PAIRS:
            rp = records_path(model, "T3T6-rep", tag)
            done = ok_count(rp)
            if done >= 100:
                log(f"[repeat-pilot] {model} {tag}: {done} already done, skipping")
                continue
            log(f"[repeat-pilot] {model} {tag}: 100 items")
            run_eval("T3T6-rep", vendor, model, [], 3600, tag=tag, elicit=True, max_items=100)
    # pilot gate: confidence extraction rate
    for _vendor, model, _cap in GAP_PAIRS:
        for tag in ("run1", "run2", "run3"):
            rp = records_path(model, "T3T6-rep", tag)
            recs = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
            ok = [r for r in recs if not r.get("error")]
            if not ok:
                abort(f"repeat pilot {model} {tag}: no successful records")
            crate = sum(1 for r in ok if r.get("self_confidence") is not None) / len(ok)
            log(f"[repeat-pilot] {model} {tag}: confidence extraction rate {crate:.0%} ({len(ok)} items)")
            if crate < 0.80:
                abort(f"repeat pilot {model} {tag}: confidence extraction rate {crate:.0%} < 80%, check the elicitation protocol")

    # ---------- repeat sampling: full run ----------
    for tag in ("run1", "run2", "run3"):
        for vendor, model, cap in GAP_PAIRS:
            rp = records_path(model, "T3T6-rep", tag)
            done = ok_count(rp)
            if done >= 1350:
                log(f"[repeat] {model} {tag}: already done, skipping")
                continue
            log(f"[repeat] {model} {tag}: {done}/1350 -> full run")
            run_eval("T3T6-rep", vendor, model, [], 3 * 3600, tag=tag, elicit=True)
            done = ok_count(rp)
            reason = gates(rp, vendor, 1350, cap, "T3T6-rep")
            if reason:
                abort(f"repeat {model} {tag}: {reason}")
            log(f"[repeat] {model} {tag}: done {done}/1350")

    # ---------- analysis ----------
    log("[analysis] make_iiu --all / make_gap ×2 / osr ×7")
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
    log("all done ✓ results in derived/stats/ (iiu_summary.md, gap_*.json, osr.json)")


if __name__ == "__main__":
    main()
