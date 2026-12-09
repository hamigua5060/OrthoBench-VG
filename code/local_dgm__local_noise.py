#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local noise floor: run the same skill on the same model twice and take the 95th percentile of the composite index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import skill_stats as ST  # noqa: E402


def main() -> None:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    a = ST.load_run(Path(sys.argv[1]))
    b = ST.load_run(Path(sys.argv[2]))
    target_n = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    by_task = ST.task_deltas(a, b)
    s = ST.summarize(by_task, target_n=target_n)
    floor = abs(s["z_p95"])
    out = {
        "run_a": sys.argv[1],
        "run_b": sys.argv[2],
        "target_n": target_n,
        "n_items": s["n_items"],
        "n_tasks": s["n_tasks"],
        "z_p05": s["z_p05"],
        "z_p95": s["z_p95"],
        "noise_floor": floor,
        "per_task_flip": s["per_task_flip"],
    }
    (paths.LOCAL / "noise_floor.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"repeat measurement: n={s['n_items']} tasks={s['n_tasks']} z_p05={s['z_p05']:+.4f} z_p95={s['z_p95']:+.4f}"
    )
    print(f"noise floor = {floor:.4f} → accept threshold = {2 * floor:.4f}")


if __name__ == "__main__":
    main()
