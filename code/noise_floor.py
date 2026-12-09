#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-floor calibration (pre-specified protocol, amendment A1).

Runs the same skill on the same model twice (K=2) and uses the per-item differences to estimate how much the score moves when nothing changes,
scaled to the size of the evaluation set used for accept decisions (val=915). The result is the noise floor.

  python noise_floor.py sample  --n-per-task 50
  python noise_floor.py analyze --run-a <k1.jsonl> --run-b <k2.jsonl> --target-n 915
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import make_split_dgm as msd  # noqa: E402
import skill_stats as st  # noqa: E402

SEED = 20261104


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in Path(p).open(encoding="utf-8") if line.strip()]


def cmd_sample(args) -> None:
    rows = load(args.records)
    rng = random.Random(SEED)
    out = []
    for t in st.TASKS:
        pool = [r for r in rows if r["Task"] == t]
        by_group: dict[str, list[dict]] = {}
        for r in pool:
            by_group.setdefault(msd.group_key(r), []).append(r)
        groups = list(by_group)
        rng.shuffle(groups)
        picked: list[dict] = []
        for g in groups:
            if len(picked) >= args.n_per_task:
                break
            picked += by_group[g]
        out += picked[: args.n_per_task]
    path = paths.DATA / "derived" / "noise_subset.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {t: sum(1 for r in out if r["Task"] == t) for t in st.TASKS}
    print(f"wrote {path}  n={len(out)}  {counts}")


def cmd_analyze(args) -> None:
    a = st.load_run(Path(args.run_a))
    b = st.load_run(Path(args.run_b))
    by_task = st.task_deltas(a, b)
    if not by_task:
        raise SystemExit("the two runs have no items to pair")

    print(f"shared items {len(set(a) & set(b))}")
    for t in st.TASKS:
        v = by_task.get(t)
        if not v:
            continue
        mean = sum(v) / len(v)
        sd = (sum((x - mean) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
        print(
            f"  {t}: n={len(v):4d} mean diff={mean:+.4f} per-item SD={sd:.4f} "
            f"flip rate={sum(1 for x in v if x != 0) / len(v):.3f}"
        )

    s = st.summarize(by_task, args.target_n)
    floor = abs(s["z_p95"])
    print(f"\ncomposite index z at target n={args.target_n} (difference between two identical runs):")
    print(f"  5th percentile {s['z_p05']:+.4f} | 95th percentile {s['z_p95']:+.4f}")
    print(f"  **noise floor = {floor:.4f}**")

    out = {
        "n_pairs": s["n_items"],
        "target_n": args.target_n,
        "seed": SEED,
        "noise_floor": floor,
        "z_p05": s["z_p05"],
        "z_p95": s["z_p95"],
        "per_task_mean": s["per_task_mean"],
        "per_task_flip": s["per_task_flip"],
        "run_a": str(args.run_a),
        "run_b": str(args.run_b),
    }
    paths.STATS.mkdir(parents=True, exist_ok=True)
    (paths.STATS / "noise_floor.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("-> derived/stats/noise_floor.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--records", default=str(paths.DGM / "splits_dgm" / "val.jsonl"))
    s.add_argument("--n-per-task", type=int, default=50)
    s.set_defaults(func=cmd_sample)
    a = sub.add_parser("analyze")
    a.add_argument("--run-a", required=True)
    a.add_argument("--run-b", required=True)
    a.add_argument("--target-n", type=int, default=915)
    a.set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
