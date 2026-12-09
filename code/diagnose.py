#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mechanism diagnosis (pre-specified protocol): apply one skill to four diagnostic arms to tell whether a gain comes from reading the image or from guessing the prior.

Every arm keeps only items whose pair_id is in the held-out test split (no val/dev leakage).
  S2 text-only floor (no image) / S1 lesion and random occlusion / T3-MCQ probe / S4 grid

  python diagnose.py --state-dir evolve_state --models glm-4.6v --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import skill_io  # noqa: E402
import skill_stats as st  # noqa: E402

TEST = paths.DGM / "splits_dgm" / "test.jsonl"
LITE = paths.LITE
ARMS = {
    "S2": ("S2-textonly", True),
    "S1_lesion": ("S1-occlude-lesion", False),
    "S1_random": ("S1-occlude-random", False),
    "T3_MCQ": ("T3-mcq", False),
    "S4_grid": ("S4-grid", False),
}


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model)


def build_arms(root: Path, max_items: int = 0,
               pair_source: Path | None = None) -> dict[str, Path]:
    src = pair_source or TEST
    test_ids = {json.loads(line)["ID"] for line in Path(src).open(encoding="utf-8")}
    out = {}
    for arm, (subset, _) in ARMS.items():
        src_dir = paths.SUBSETS / subset
        rows = [
            json.loads(line)
            for line in (src_dir / "annotations.jsonl").open(encoding="utf-8")
        ]
        keep = [r for r in rows if r.get("pair_id") in test_ids]
        if max_items:
            keep = keep[:max_items]
        dst = root / arm
        (dst / "images").mkdir(parents=True, exist_ok=True)
        for r in keep:
            if r.get("image_root") == "subset" and r.get("Image"):
                s_path, d_path = src_dir / r["Image"], dst / r["Image"]
                d_path.parent.mkdir(parents=True, exist_ok=True)
                if not d_path.exists():
                    shutil.copy2(s_path, d_path)
        with (dst / "annotations.jsonl").open("w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out[arm] = dst
        print(f"  {arm:10s} ← {subset:20s} n={len(keep)}")
    return out


def run_arm(
    model: str, vendor: str, arm_dir: Path, skill: Path, sid: str, arm: str, args
) -> Path:
    out = paths.RUNS / slug(model) / "records" / f"diag-{arm}-skill-{sid}.jsonl"
    arm_ids = {json.loads(line)["ID"] for line in (arm_dir / "annotations.jsonl").open(encoding="utf-8")}
    n_arm = len(arm_ids)
    if out.exists() and not args.force:
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8")
                if not json.loads(line).get("error")}
        if arm_ids <= done:
            print(f"    {model}/{arm}: {len(done & arm_ids)}/{n_arm} items already done, skipping")
            return out
    cmd = [
        sys.executable,
        str(HERE / "skill_runner.py"),
        "--skill",
        str(skill),
        "--subset",
        str(arm_dir),
        "--data-root",
        str(LITE),
        "--vendor",
        vendor,
        "--model",
        model,
        "--no-thinking",
        "--workers",
        str(args.workers),
        "--run-tag",
        f"diag-{arm}",
    ]
    if ARMS[arm][1]:
        cmd.append("--no-image")
    print(f"    {model}/{arm}: running {n_arm} items")
    subprocess.run(
        cmd,
        check=True,
        cwd=str(HERE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    hits = sorted(
        (paths.RUNS / slug(model) / "records").glob(
            f"*-skill-{sid}-diag-{arm}.jsonl")
    )
    return hits[-1]


def base_for(model: str, subset: str) -> Path:
    return paths.RUNS / slug(model) / "records" / f"{subset}-base.jsonl"


def delta_vs_base(base_p: Path, run_p: Path) -> dict:
    base, cand = st.load_run(base_p), st.load_run(run_p)
    by_task = st.task_deltas(base, cand)
    return st.summarize(by_task, target_n=len(cand))


def intact_delta(model: str, sid: str, pair_ids: set[str]) -> dict | None:
    """Δ on the intact images for the same pair_ids (from the test skill records of the transfer stage)."""
    cands = sorted(
        (paths.RUNS / slug(model) / "records").glob(f"*-skill-{sid}.jsonl"),
        key=lambda q: q.stat().st_size, reverse=True,
    )
    run_p = cands[0] if cands else None
    base_p = (
        paths.RUNS / slug(model) / "records" / "OrthoBench-VG-lite-base.jsonl"
    )
    if run_p is None or not run_p.exists() or not base_p.exists():
        return None
    base, cand = st.load_run(base_p), st.load_run(run_p)
    by_task: dict[str, list[float]] = {}
    for i, ra in base.items():
        if i not in pair_ids:
            continue
        rb = cand.get(i)
        if rb is None:
            continue
        d = st.per_item_delta(ra, rb)
        if d is not None:
            by_task.setdefault(ra["task"], []).append(d)
    if not by_task:
        return None
    n = sum(len(v) for v in by_task.values())
    return st.summarize(by_task, target_n=n)


def verdict(d_intact: float | None, d_s2: float | None) -> str:
    """Verdict rule of the pre-specified protocol."""
    if d_intact is None or d_s2 is None:
        return "missing data"
    if d_intact <= 0:
        return "no gain (not assessed)"
    ratio = d_s2 / d_intact
    if ratio >= 0.50:
        return f"prior shortcut dominant (ΔS2/Δintact={ratio:.2f})"
    if ratio >= 0.20:
        return f"mixed (ΔS2/Δintact={ratio:.2f})"
    return f"visual evidence dominant (ΔS2/Δintact={ratio:.2f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", type=Path, default=paths.DGM / "evolve_state")
    ap.add_argument(
        "--skill", default=None, help="path to skill.json; default: the best candidate in state"
    )
    ap.add_argument(
        "--skill-id", default=None, help="archive candidate id (overrides state.best)"
    )
    ap.add_argument(
        "--models", nargs="*", default=["glm-4.6v", "glm-4.6v-flash", "qwen3-vl-plus"]
    )
    ap.add_argument(
        "--vendors",
        nargs="*",
        default=None,
        help="one per --models entry; inferred from the built-in table if omitted",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-items", type=int, default=0, help="truncate each arm to this many items (smoke tests only)")
    ap.add_argument(
        "--pair-source", type=Path, default=None,
        help="keep only pair_ids listed in this file (the same items as the transfer stage)",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    vendor_map = {
        "glm-4.6v": "zhipu",
        "glm-4.6v-flash": "zhipu",
        "qwen3-vl-plus": "dashscope",
        "ernie-4.5-turbo-vl": "qianfan",
        "deepseek-flash": "deepseek",
        "ling-3.0-flash-vl": "ling",
    }
    vendors = args.vendors or [vendor_map[m] for m in args.models]

    if args.skill:
        skill_p = Path(args.skill)
        cid = args.skill_id or skill_p.parent.name
    else:
        state = json.loads((args.state_dir / "state.json").read_text(encoding="utf-8"))
        cid = args.skill_id or state.get("best")
        if not cid:
            sys.exit("state.json has no best candidate")
        skill_p = args.state_dir / "skills" / cid / "skill.json"
    skill = json.loads(skill_p.read_text(encoding="utf-8"))
    skill_p = skill_io.normalized_skill_copy(skill_p, args.state_dir / "_normalized", cid)
    skill = json.loads(skill_p.read_text(encoding="utf-8"))
    sid = skill["skill_id"]
    print(f"skill {sid} ({skill_p})")

    arms_root = args.state_dir / "diag"
    if not args.dry_run:
        print("building test-only diagnostic arms:")
        arm_dirs = build_arms(arms_root, args.max_items, args.pair_source)
    else:
        arm_dirs = {k: arms_root / k for k in ARMS}

    results: dict[str, dict] = {}
    for model, vendor in zip(args.models, vendors):
        print(f"\n[{model}]")
        results[model] = {}
        if args.dry_run:
            for arm in ARMS:
                print(f"  [dry] {arm} → diag-{arm}-skill-{sid}.jsonl")
            continue
        for arm, arm_dir in arm_dirs.items():
            subset = ARMS[arm][0]
            bp = base_for(model, subset)
            if not bp.exists():
                print(f"    {model}/{arm}: missing baseline {bp.name}, skipping")
                continue
            run = run_arm(model, vendor, arm_dir, skill_p, sid, arm, args)
            d = delta_vs_base(bp, run)
            results[model][arm] = d
            print(f"    {arm:10s} n={d.get('n_items'):4d} z={d.get('z_median'):+.4f}")

    if args.dry_run:
        return

    pair_ids: dict[str, set[str]] = {}
    for arm, arm_dir in arm_dirs.items():
        pair_ids[arm] = {
            json.loads(line).get("pair_id")
            for line in (arm_dir / "annotations.jsonl").open(encoding="utf-8")
        }
    for model, arms in results.items():
        intact = intact_delta(model, sid, pair_ids.get("S2", set()))
        arms["_intact"] = intact or {}
        dz = (intact or {}).get("z_median")
        ds2 = (arms.get("S2") or {}).get("z_median")
        arms["_verdict"] = verdict(dz, ds2)
        dl = (arms.get("S1_lesion") or {}).get("z_median")
        dr = (arms.get("S1_random") or {}).get("z_median")
        arms["_occlusion_gap"] = (
            round(dl - dr, 4) if dl is not None and dr is not None else None
        )

    out_p = paths.STATS / "diagnosis.json"
    out_p.parent.mkdir(exist_ok=True)
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            if prev.get("skill_id") == sid:
                merged = prev.get("arms", {})
                merged.update(results)
                results = merged
        except json.JSONDecodeError:
            pass
    out_p.write_text(
        json.dumps({"skill_id": sid, "arms": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Mechanism diagnosis (pre-specified protocol)",
        "",
        f"Skill `{sid}`",
        "",
        "| Model | Arm | n | Δz | p05 |",
        "|---|---|---|---|---|",
    ]
    for model, arms in results.items():
        for arm, d in arms.items():
            if arm.startswith("_"):
                continue
            lines.append(
                f"| {model} | {arm} | {d.get('n_items')} | {d.get('z_median'):+.4f} | "
                f"{d.get('z_p05'):+.4f} |"
            )
    lines += [
        "",
        "## H3 verdict",
        "",
        "| Model | Δintact | ΔS2 | Occlusion drop | Verdict |",
        "|---|---|---|---|---|",
    ]
    for model, arms in results.items():
        it = arms.get("_intact") or {}
        s2 = arms.get("S2") or {}
        lines.append(
            f"| {model} | {it.get('z_median')} | {s2.get('z_median')} | "
            f"{arms.get('_occlusion_gap')} | {arms.get('_verdict')} |"
        )
    (paths.STATS / "diagnosis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"\n-> {out_p}")


if __name__ == "__main__":
    main()
