#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect the evolution / transfer / diagnosis results into the tables used in the paper (pre-specified protocol).

python report.py            # reads whatever exists and marks missing parts as "not produced"
python report.py --out derived/stats/tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
STATS = paths.STATS


def jload(p: Path) -> dict | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def table_evolution(state: dict | None) -> list[str]:
    lines = ["## Table A | Evolution archive", ""]
    if not state:
        return lines + ["(not produced: `evolve_state/state.json` does not exist)", ""]
    lines += [
        "| Candidate | Generation | parent | Mutation | z | accepted |",
        "|---|---|---|---|---|---|",
    ]
    for c in state.get("candidates", []):
        r = c.get("result") or {}
        z = r.get("z_median")
        lines.append(
            f"| {c['id']} | {c.get('gen')} | {c.get('parent') or '—'} | "
            f"{c.get('mutation', '')[:48]} | {z:+.4f} | {'yes' if c.get('accepted') else 'no'} |"
            if isinstance(z, (int, float))
            else f"| {c['id']} | {c.get('gen')} | {c.get('parent') or '—'} | {c.get('mutation', '')[:48]} | — | — |"
        )
    acc = state.get("accepted", [])
    lines += ["", f"accepted: {len(acc)}; best = `{state.get('best')}`", ""]
    return lines


def table_transfer(t: dict | None) -> list[str]:
    lines = ["## Table B | Transfer matrix", ""]
    if not t or not t.get("rows"):
        return lines + ["(not produced: `derived/stats/transfer_matrix.json` does not exist)", ""]
    lines += [
        "| Model | Role | n | Δz | p05 | retention | Negative transfer |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in t["rows"]:
        ret = r.get("retention")
        lines.append(
            f"| {r['model']} | {r['role']} | {r['n']} | {r['z']:+.4f} | {r['z_p05']:+.4f} | "
            f"{ret if ret is not None else '—'} | {'yes' if r.get('negative_transfer') else 'no'} |"
        )
    lines.append("")
    return lines


def table_mechanism(d: dict | None) -> list[str]:
    lines = ["## Table C | Mechanism diagnosis (H3)", ""]
    if not d:
        return lines + ["(not produced: `derived/stats/diagnosis.json` does not exist)", ""]
    lines += ["| Model | Arm | n | Δz | p05 |", "|---|---|---|---|---|"]
    for model, arms in d.get("arms", {}).items():
        for arm, r in arms.items():
            if arm.startswith("_") or not isinstance(r, dict):
                continue
            lines.append(
                f"| {model} | {arm} | {r.get('n_items')} | {r.get('z_median'):+.4f} | {r.get('z_p05'):+.4f} |"
            )
    lines += ["", "| Model | Δintact | ΔS2 | Occlusion drop | Verdict |", "|---|---|---|---|---|"]
    for model, arms in d.get("arms", {}).items():
        it = arms.get("_intact") or {}
        s2 = arms.get("S2") or {}
        lines.append(
            f"| {model} | {it.get('z_median')} | {s2.get('z_median')} | "
            f"{arms.get('_occlusion_gap')} | {arms.get('_verdict')} |"
        )
    lines.append("")
    return lines


def branch(state: dict | None, t: dict | None, d: dict | None) -> str:
    """The four-branch decision of the pre-specified protocol."""

    def zof(rows, role):
        for r in rows or []:
            if r.get("role") == role:
                return r.get("z")
        return None

    if not t or not t.get("rows"):
        return "undecided: transfer not run yet"
    dz = zof(t["rows"], "source")
    if dz is None or dz <= 0.21:
        return "Branch 1 (evolution ineffective): the source model did not pass the accept threshold → main conclusion: open-ended skill evolution is not better than the textbook baseline"
    rets = [
        r["retention"]
        for r in t["rows"]
        if r.get("role") != "source" and r.get("retention") is not None
    ]
    if rets and sorted(rets)[len(rets) // 2] < 0.2:
        return "Branch 2 (transfer failed): median retention < 0.2 → main conclusion: skills must be re-evolved for each deployment"
    verdicts = [a.get("_verdict", "") for a in (d or {}).get("arms", {}).values()]
    if any(v.startswith("prior shortcut") for v in verdicts):
        return "Branch 3 (prior shortcut): ΔS2/Δintact ≥ 0.5 → main conclusion: evolution finds a shortcut, not visual ability"
    if verdicts:
        return "Branch 4 (fully positive): the gain holds beyond the S2 floor → main conclusion: a shared failure mode can be fixed once"
    return "undecided: mechanism diagnosis not run yet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=paths.DGM / "evolve_state" / "state.json")
    ap.add_argument("--label", default=None, help="arm name (e.g. arm1 / arm2), used in the title")
    ap.add_argument("--out", type=Path, default=STATS / "tables.md")
    args = ap.parse_args()

    state = jload(args.state)
    transfer = jload(STATS / "transfer_matrix.json")
    diag = jload(STATS / "diagnosis.json")
    noise = jload(STATS / "noise_floor.json") or {}

    label = args.label or args.state.parent.name
    lines = [f"# DGM skill evolution: results ({label})", ""]
    if noise:
        lines += [
            f"- Noise floor: **{noise.get('noise_floor'):.4f}** (accept threshold "
            f"{2 * noise.get('noise_floor', 0):.4f})",
            "",
        ]
    lines += [f"**Branch decision:** {branch(state, transfer, diag)}", ""]
    lines += table_evolution(state)
    lines += table_transfer(transfer)
    lines += table_mechanism(diag)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
