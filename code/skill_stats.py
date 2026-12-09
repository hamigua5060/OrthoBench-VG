#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared statistics for skill evolution (the composite index z of the pre-specified protocol).

Used by noise_floor.py (noise floor) and evolve.py (accept decision), so both use the same computation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]


def load_run(path: Path) -> dict[str, dict]:
    out = {}
    for line in Path(path).open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error"):
            continue
        if r["id"] not in out or out[r["id"]].get("error"):
            out[r["id"]] = r
    return out


def per_item_delta(a: dict, b: dict) -> float | None:
    """Score difference between two runs of the same item (b − a), oriented so that larger is better."""
    pa, pb = a.get("score"), b.get("score")
    if not isinstance(pa, dict) or not isinstance(pb, dict):
        return None
    for key, sign in (("exact", 1), ("f1", 1), ("abs_err", -1), ("mae", -1)):
        if key in pa and key in pb:
            return sign * (pb[key] - pa[key])
    return None


def task_deltas(
    run_a: dict[str, dict], run_b: dict[str, dict]
) -> dict[str, list[float]]:
    by_task: dict[str, list[float]] = {}
    for i, ra in run_a.items():
        rb = run_b.get(i)
        if rb is None:
            continue
        d = per_item_delta(ra, rb)
        if d is not None:
            by_task.setdefault(ra["task"], []).append(d)
    return by_task


def _sd(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5


def composite_distribution(
    by_task: dict[str, list[float]],
    target_n: int,
    n_boot: int = 2000,
    seed: int = 20261104,
) -> list[float]:
    """Resample the per-item differences to size target_n and return the bootstrap distribution of the composite index z.

    z = the equally weighted mean of (Δ_t / SD_t) over the six tasks; SD_t is the paired SD of that resample.
    """
    rng = random.Random(seed)
    tasks = [t for t in TASKS if by_task.get(t)]
    if not tasks:
        return []
    per_task = max(1, target_n // len(tasks))
    out = []
    for _ in range(n_boot):
        vals = []
        for t in tasks:
            v = by_task[t]
            draw = [v[rng.randrange(len(v))] for _ in range(per_task)]
            sd = _sd(draw)
            mean = sum(draw) / len(draw)
            if sd > 1e-12:
                vals.append(mean / sd)
            else:
                # zero variance for this task in the resample (all differences equal): division by 0 is undefined,
                # so the task is left out of the composite; a 1e-9 fallback would inflate z to around 1e8
                vals.append(0.0)
        out.append(sum(vals) / len(vals))
    out.sort()
    return out


def summarize(
    by_task: dict[str, list[float]], target_n: int, n_boot: int = 2000
) -> dict:
    dist = composite_distribution(by_task, target_n, n_boot)
    if not dist:
        return {"n_tasks": 0}
    return {
        "n_tasks": len([t for t in TASKS if by_task.get(t)]),
        "n_items": sum(len(v) for v in by_task.values()),
        "per_task_mean": {
            t: round(sum(v) / len(v), 4) for t, v in by_task.items() if v
        },
        "per_task_flip": {
            t: round(sum(1 for x in v if x != 0) / len(v), 4)
            for t, v in by_task.items()
            if v
        },
        "z_median": round(dist[len(dist) // 2], 4),
        "z_p05": round(dist[int(0.05 * len(dist))], 4),
        "z_p95": round(dist[int(0.95 * len(dist))], 4),
    }
