#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""迁移矩阵（预设协议 §5）：把同一个最优技能包投到各 target 模型，算 Δt / retention。

python transfer.py --state-dir evolve_state --dry-run
python transfer.py --state-dir evolve_state --models glm-4.6v glm-4.6v-flash qwen3-vl-plus ...
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import skill_io  # noqa: E402
import skill_stats as st  # noqa: E402

BASE = str(paths.RUNS / "{slug}" / "records" / "OrthoBench-VG-lite-base.jsonl")
SKILL_RUNS = str(paths.RUNS / "{slug}" / "records" / "test-skill-{sid}.jsonl")
SKILL_SPLIT = "test_300"

# 预设协议 §2 的模型清单：源 + 5 个 target（qwen3-vl-flash 已下线，不进矩阵）
MODELS = [
    ("glm-4.6v", "zhipu", "source"),
    ("glm-4.5v", "zhipu", "same-family"),
    ("qwen3-vl-plus", "dashscope", "cross-family"),
    ("ernie-4.5-turbo-vl", "qianfan", "cross-family"),
    ("deepseek-flash", "deepseek", "cross-family"),
    ("ling-3.0-flash-vl", "ling", "cross-family"),
    ("internvl3-38b", "qianfan", "cross-family-supplementary"),
]


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model)


def make_subset(n_per_task: int) -> Path:
    """按任务分层取前 n 条（test 已按患者分组切分，这里只做确定性截断）。"""
    out = paths.DGM / "splits_dgm" / f"test_{n_per_task}.jsonl"
    rows = [
        json.loads(l)
        for l in (paths.DGM / "splits_dgm" / "test.jsonl").open(encoding="utf-8")
    ]
    keep = []
    for t in ("T1", "T2", "T3", "T4", "T5", "T6"):
        keep += [r for r in rows if r["Task"] == t][:n_per_task]
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in keep)
    out.write_text(body + "\n", encoding="utf-8")
    return out


def run_one(model: str, vendor: str, skill_path: Path, sid: str, args) -> Path | None:
    records_p = paths.DGM / "splits_dgm" / "test.jsonl"
    if args.max_items:
        records_p = make_subset(args.max_items)
    out = paths.RUNS / slug(model) / "records" / f"{records_p.stem}-skill-{sid}.jsonl"
    expect = args.expect_n if not args.max_items else args.max_items * 6
    if out.exists() and not args.force:
        n = sum(1 for _ in out.open(encoding="utf-8"))
        if n >= expect:
            print(f"  {model}: 已有 {n} 条，跳过")
            return out
    cmd = [
        sys.executable,
        str(HERE / "skill_runner.py"),
        "--skill",
        str(skill_path),
        "--records",
        str(records_p),
        "--vendor",
        vendor,
        "--model",
        model,
        "--no-thinking",
        "--workers",
        str(args.workers),
    ]
    if args.rpm:
        cmd += ["--rpm", str(args.rpm)]
    print(f"  {model}: {' '.join(cmd[-6:])}")
    subprocess.run(
        cmd,
        check=True,
        cwd=str(HERE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    return out if out.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", type=Path, default=paths.DGM / "evolve_state")
    ap.add_argument(
        "--skill-id",
        default=None,
        help="指定归档中的候选（默认取 state.best）；无 accept 时用综合指数最高者",
    )
    ap.add_argument("--models", nargs="*", default=[m for m, _, _ in MODELS])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rpm", type=int, default=None)
    ap.add_argument("--expect-n", type=int, default=3152)
    ap.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="按任务分层截断（预设协议修订 A7；0=全量 test）",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state_p = args.state_dir / "state.json"
    if not state_p.exists():
        sys.exit(f"找不到 {state_p}——进化还没开始")
    state = json.loads(state_p.read_text(encoding="utf-8"))
    bid = args.skill_id or state.get("best")
    if not bid:
        sys.exit("state.json 里没有 best 候选")
    skill_path = args.state_dir / "skills" / bid / "skill.json"
    skill = json.loads(skill_path.read_text(encoding="utf-8"))
    skill_path = skill_io.normalized_skill_copy(
        skill_path, args.state_dir / "_normalized", bid
    )
    skill = json.loads(skill_path.read_text(encoding="utf-8"))
    sid = skill["skill_id"]
    print(f"best = {bid}  skill_id = {sid}  ({skill_path})")
    print(f"test = 3,152 条；模型 {len(args.models)} 个")

    rows = []
    for model, vendor, role in MODELS:
        if model not in args.models:
            continue
        base_p = Path(BASE.format(slug=slug(model)))
        if not base_p.exists():
            alt = base_p.parent / f"{SKILL_SPLIT}-skill-identity.jsonl"
            if not alt.exists():
                print(f"  {model}: 缺基线记录 {base_p}，也没有 identity 臂，跳过")
                continue
            print(f"  {model}: 无历史基线，改用本次 identity 臂 {alt.name}")
            base_p = alt
        if args.dry_run:
            print(
                f"  [dry] {model} ({role}) → {SKILL_RUNS.format(slug=slug(model), sid=sid)}"
            )
            continue
        run_p = run_one(model, vendor, skill_path, sid, args)
        if run_p is None:
            print(f"  {model}: 未产出记录")
            continue
        base, cand = st.load_run(base_p), st.load_run(run_p)
        by_task = st.task_deltas(base, cand)
        s = st.summarize(by_task, target_n=len(cand))
        missing = [t for t in st.TASKS if t not in by_task]
        row = {
            "model": model,
            "role": role,
            "n": s.get("n_items", 0),
            "z": None if missing else s.get("z_median"),
            "z_p05": None if missing else s.get("z_p05"),
            "flip": s.get("per_task_flip", {}),
            "per_task_mean": s.get("per_task_mean", {}),
        }
        if missing:
            row["partial"] = True
            row["missing_tasks"] = missing
            print(f"  {model}: 缺任务 {missing}，只记逐任务值，不计算综合指数")
        else:
            print(
                f"  {model}: n={s.get('n_items')} z={s.get('z_median'):+.4f} "
                f"p05={s.get('z_p05'):+.4f}"
            )
        rows.append(row)

    if args.dry_run or not rows:
        return

    src = next((r for r in rows if r["role"] == "source"), None)
    dz = src["z"] if src and src["z"] else None
    for r in rows:
        r["retention"] = round(r["z"] / dz, 3) if dz and r["z"] is not None else None
        r["negative_transfer"] = bool(
            r["z"] is not None and r["z"] < 0 and (r["z_p05"] or 0) < 0
        )

    out = paths.STATS / "transfer_matrix.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        try:
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("skill_id") == sid:
                keep = {r["model"]: r for r in prev.get("rows", [])}
                for r in rows:
                    keep[r["model"]] = r
                rows = list(keep.values())
        except json.JSONDecodeError:
            pass
    out.write_text(
        json.dumps(
            {"best": bid, "skill_id": sid, "rows": rows}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    lines = [
        "# 迁移矩阵",
        "",
        f"- best = `{bid}`，skill_id = `{sid}`",
        "",
        "| 模型 | 角色 | n | Δz | p05 | retention | 负迁移 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['role']} | {r['n']} | {r['z']:+.4f} | {r['z_p05']:+.4f} | "
            f"{r['retention'] if r['retention'] is not None else '—'} | "
            f"{'是' if r['negative_transfer'] else '否'} |"
        )
    (paths.STATS / "transfer_matrix.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
