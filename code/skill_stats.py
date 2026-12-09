#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""技能进化的公共统计口径（预设协议 §4 的综合指数 z）。

被 noise_floor.py（噪声下限）与 evolve.py（accept 判定）共用，保证两处算法一致。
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
    """同一题两次运行的分数差（b − a），方向统一为"越大越好"。"""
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
    """把逐条差值重采到 target_n 规模，返回综合指数 z 的 bootstrap 分布。

    z = 六任务 (Δ_t / SD_t) 的等权均值；SD_t 取该次重采样的配对 SD。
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
                # 该任务在重采样里零方差（逐条差值完全相同）：除以 0 无定义，
                # 保守地不计入综合指数，避免 1e-9 兜底把 z 放大到 1e8 量级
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
