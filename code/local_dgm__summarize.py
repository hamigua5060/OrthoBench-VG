#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarise the baseline and skill records of each local model as six-task metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths


def qwk(pairs):
    """Quadratic weighted kappa (as defined in the paper)."""
    if not pairs:
        return None
    cats = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    n = len(pairs)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    O = [[0] * k for _ in range(k)]
    for g, p in pairs:
        O[idx[g]][idx[p]] += 1
    row = [sum(O[i]) for i in range(k)]
    col = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2) if k > 1 else 0
            e = row[i] * col[j] / n
            num += w * O[i][j]
            den += w * e
    return 1 - num / den if den else 0.0


def summarize(path: Path) -> dict:
    rs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    rs = [r for r in rs if not r.get("error")]
    by = {}
    for r in rs:
        by.setdefault(r["task"], []).append(r)
    out = {"n": len(rs), "parse_fail": sum(1 for r in rs if not r.get("parse_ok"))}

    t1 = by.get("T1", [])
    if t1:
        out["T1_acc"] = sum((r.get("score") or {}).get("exact", 0) for r in t1) / len(
            t1
        )

    for t, key in (("T2", "T2_mF1"), ("T3", "T3_setF1")):
        v = by.get(t, [])
        if v:
            out[key] = sum((r.get("score") or {}).get("f1", 0) for r in v) / len(v)

    t4 = by.get("T4", [])
    if t4:
        out["T4_acc"] = sum((r.get("score") or {}).get("exact", 0) for r in t4) / len(
            t4
        )
        pairs = [
            (int(r["gt_answer"]), int(r["parsed_answer"]))
            for r in t4
            if isinstance(r.get("parsed_answer"), (int, float))
            and str(r.get("gt_answer")).lstrip("-").isdigit()
        ]
        out["T4_qwk"] = qwk(pairs) if pairs else None

    t5 = by.get("T5", [])
    if t5:
        cnt = [r for r in t5 if isinstance(r.get("parsed_answer"), (int, float))]
        lvl = [r for r in t5 if isinstance(r.get("parsed_answer"), str)]
        if cnt:
            out["T5_count_acc"] = sum(
                (r.get("score") or {}).get("exact", 0) for r in cnt
            ) / len(cnt)
        if lvl:
            out["T5_level_acc"] = sum(
                (r.get("score") or {}).get("exact", 0) for r in lvl
            ) / len(lvl)

    t6 = by.get("T6", [])
    if t6:
        errs = [(r.get("score") or {}).get("abs_err") for r in t6]
        errs = [e for e in errs if isinstance(e, (int, float))]
        if errs:
            out["T6_mae"] = sum(errs) / len(errs)
    return out


def main() -> None:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.LOCAL / "runs"
    rows = []
    for d in sorted(base.glob("*/")):
        for f in sorted(d.glob("*.jsonl")):
            s = summarize(f)
            s["model"] = d.name
            s["tag"] = f.stem
            rows.append(s)
    hdr = f"{'model':16s} {'tag':18s} {'n':>4s} {'T1':>6s} {'T2':>6s} {'T3':>6s} {'T4':>6s} {'QWK':>6s} {'T5cnt':>6s} {'T5lvl':>6s} {'T6MAE':>7s} {'fail':>4s}"
    print(hdr)
    for s in rows:

        def f(k, p=0):
            v = s.get(k)
            return (
                "—" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
            )

        print(
            f"{s['model']:16s} {s['tag']:18s} {s['n']:4d} {f('T1_acc', 2):>6s} {f('T2_mF1', 3):>6s} "
            f"{f('T3_setF1', 3):>6s} {f('T4_acc', 2):>6s} {f('T4_qwk', 3):>6s} {f('T5_count_acc', 2):>6s} "
            f"{f('T5_level_acc', 2):>6s} {f('T6_mae', 1):>7s} {s['parse_fail']:4d}"
        )
    out = paths.LOCAL / "baseline_summary.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
