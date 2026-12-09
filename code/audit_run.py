#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
In-run auditor (catches problems early): call it after every evaluation batch. It reports
  1) completion and error / parse-failure rates
  2) answer diversity per task (number of distinct answers / top-answer share = collapse warning)
  3) token use and projected cost (vendor price table)
  4) optional: early Δ against records of another mode, aligned by pair_id
Usage:
  python audit_run.py --run records/deepseek-flash/records/OrthoBench-VG-lite-thinking.jsonl \
                      [--vendor deepseek] [--mode thinking] [--compare ../OrthoBench-VG-lite-base.jsonl]
Exit code 2 = a warning fired (collapse / parse rate / projected cost over threshold), so batch scripts can stop further batches.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PRICE = {  # CNY per million tokens: (input, output); for deepseek the caller passes a time-of-day multiplier
    "dashscope": (0.15, 1.5), "zhipu": (1.0, 3.0), "qianfan": (3.0, 9.0),
    "deepseek": (1.0, 4.0), "ling": (0.0, 0.0), "kimi": (20.0, 100.0),
}
WARN = {"parse_fail": 0.05, "collapse_share": 0.90, "cost_project": None}  # cost_project is set by the caller


def load(p):
    out = []
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:  # noqa: BLE001
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--vendor", default=None)
    ap.add_argument("--mode", default="base")
    ap.add_argument("--compare", default=None, help="records of another mode (e.g. non-thinking); prints an early Δ")
    ap.add_argument("--total", type=int, default=4631)
    ap.add_argument("--cost-cap", type=float, default=None, help="cap on projected cost (CNY); warns when exceeded")
    ap.add_argument("--no-collapse-warn", action="store_true", help="disable the collapse warning when the answer set is restricted by design (e.g. MCQ)")
    args = ap.parse_args()

    recs = load(args.run)
    ok = [r for r in recs if not r.get("error")]
    n = len(ok)
    warns = []
    if n == 0:
        print("no records yet")
        sys.exit(0)

    print(f"== audit {args.run}")
    print(f"ok {n}/{args.total} ({n/args.total:.0%}) | API errors {len(recs)-n} | parse failures {sum(1 for r in ok if not r.get('parse_ok'))}")
    pf = sum(1 for r in ok if not r.get("parse_ok")) / n
    if pf > WARN["parse_fail"]:
        warns.append(f"parse-failure rate {pf:.1%} > {WARN['parse_fail']:.0%}")

    # answer diversity / collapse warning (per task)
    for t in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        rs = [r for r in ok if r["task"] == t and r.get("parsed_answer") is not None]
        if len(rs) < 30:
            continue
        vals = [json.dumps(r["parsed_answer"], ensure_ascii=False, sort_keys=True) for r in rs]
        uniq = len(set(vals))
        top, cnt = Counter(vals).most_common(1)[0]
        share = cnt / len(rs)
        flag = ""
        if (not args.no_collapse_warn) and share > WARN["collapse_share"]:
            flag = " ⚠️collapse"
            warns.append(f"{t} top-answer share {share:.0%} ({top[:40]})")
        print(f"  {t}: n={len(rs)} distinct={uniq} top share={share:.0%}{flag}")

    # tokens / projected cost
    tin = sum(r.get("usage_prompt_tokens") or 0 for r in ok)
    tout = sum(r.get("usage_completion_tokens") or 0 for r in ok)
    if args.vendor:
        pin, pout = PRICE.get(args.vendor, (None, None))
        if pin is not None:
            proj = (tin / n * args.total * pin + tout / n * args.total * pout) / 1e6
            print(f"  mean tokens: in {tin/n:.0f} / out {tout/n:.0f} -> projected full-run cost ≈ ¥{proj:.1f}")
            if args.cost_cap and proj > args.cost_cap:
                warns.append(f"projected cost ¥{proj:.1f} > cap ¥{args.cost_cap}")

    # truncation rate
    tr = sum(1 for r in ok if r.get("finish_reason") == "length") / n
    if tr > 0.10:
        warns.append(f"truncation rate {tr:.1%} > 10%")
    if tr:
        print(f"  truncation rate {tr:.1%}")

    # early Δ (aligned with the other mode by pair_id, exact-match metrics)
    if args.compare:
        other = {r["id"]: r for r in load(args.compare) if not r.get("error") and r.get("score")}
        from collections import defaultdict
        agg = defaultdict(lambda: [0, 0, 0])  # task: [n shared, exact this, exact other]
        for r in ok:
            o = other.get(r.get("pair_id") or r["id"].split("__")[0])
            if o is None or r.get("score") is None:
                continue
            key = "exact" if "exact" in r["score"] else ("exact_set" if "exact_set" in r["score"] else None)
            if key is None:
                continue
            a = agg[r["task"]]
            a[0] += 1
            a[1] += r["score"][key]
            a[2] += o["score"].get(key, o["score"].get("exact_set", 0))
        print("  early Δ (this vs other, exact on shared items):")
        for t, (m, a, b) in sorted(agg.items()):
            if m >= 20:
                print(f"    {t}: n={m} this {a/m:.1%} vs other {b/m:.1%} (Δ{(a-b)/m:+.1%})")

    if warns:
        print("!! warnings:")
        for w in warns:
            print("   -", w)
        sys.exit(2)
    print("audit passed ✓")


if __name__ == "__main__":
    main()
