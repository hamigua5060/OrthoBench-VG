#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把进化/迁移/诊断的结果汇总成论文用表（预设协议 §8–§9）。

python report.py            # 有哪份读哪份，缺的标「未产出」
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
    lines = ["## 表 A｜进化归档", ""]
    if not state:
        return lines + ["（未产出：`evolve_state/state.json` 不存在）", ""]
    lines += [
        "| 候选 | 代 | parent | 变异 | z | accepted |",
        "|---|---|---|---|---|---|",
    ]
    for c in state.get("candidates", []):
        r = c.get("result") or {}
        z = r.get("z_median")
        lines.append(
            f"| {c['id']} | {c.get('gen')} | {c.get('parent') or '—'} | "
            f"{c.get('mutation', '')[:48]} | {z:+.4f} | {'是' if c.get('accepted') else '否'} |"
            if isinstance(z, (int, float))
            else f"| {c['id']} | {c.get('gen')} | {c.get('parent') or '—'} | {c.get('mutation', '')[:48]} | — | — |"
        )
    acc = state.get("accepted", [])
    lines += ["", f"accepted：{len(acc)} 个；best = `{state.get('best')}`", ""]
    return lines


def table_transfer(t: dict | None) -> list[str]:
    lines = ["## 表 B｜迁移矩阵", ""]
    if not t or not t.get("rows"):
        return lines + ["（未产出：`derived/stats/transfer_matrix.json` 不存在）", ""]
    lines += [
        "| 模型 | 角色 | n | Δz | p05 | retention | 负迁移 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in t["rows"]:
        ret = r.get("retention")
        lines.append(
            f"| {r['model']} | {r['role']} | {r['n']} | {r['z']:+.4f} | {r['z_p05']:+.4f} | "
            f"{ret if ret is not None else '—'} | {'是' if r.get('negative_transfer') else '否'} |"
        )
    lines.append("")
    return lines


def table_mechanism(d: dict | None) -> list[str]:
    lines = ["## 表 C｜机制诊断（H3）", ""]
    if not d:
        return lines + ["（未产出：`derived/stats/diagnosis.json` 不存在）", ""]
    lines += ["| 模型 | 臂 | n | Δz | p05 |", "|---|---|---|---|---|"]
    for model, arms in d.get("arms", {}).items():
        for arm, r in arms.items():
            if arm.startswith("_") or not isinstance(r, dict):
                continue
            lines.append(
                f"| {model} | {arm} | {r.get('n_items')} | {r.get('z_median'):+.4f} | {r.get('z_p05'):+.4f} |"
            )
    lines += ["", "| 模型 | Δintact | ΔS2 | 遮挡落差 | 判决 |", "|---|---|---|---|---|"]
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
    """预设协议 §9 的四分支判定。"""

    def zof(rows, role):
        for r in rows or []:
            if r.get("role") == role:
                return r.get("z")
        return None

    if not t or not t.get("rows"):
        return "未定：迁移尚未运行"
    dz = zof(t["rows"], "source")
    if dz is None or dz <= 0.21:
        return "分支 1（进化无效）：源模型未超过 accept 门槛 → 主结论写「开放式技能进化不优于教科书基线」"
    rets = [
        r["retention"]
        for r in t["rows"]
        if r.get("role") != "source" and r.get("retention") is not None
    ]
    if rets and sorted(rets)[len(rets) // 2] < 0.2:
        return "分支 2（迁移失败）：retention 中位数 < 0.2 → 主结论写「必须逐部署点重进化」"
    verdicts = [a.get("_verdict", "") for a in (d or {}).get("arms", {}).values()]
    if any(v.startswith("先验捷径") for v in verdicts):
        return "分支 3（先验捷径）：ΔS2/Δintact ≥ 0.5 → 主结论写「进化找到的是捷径，不是视觉能力」"
    if verdicts:
        return "分支 4（完整正向）：增益在 S2 地板之外成立 → 主结论写「共享失败模式可被一次性修复」"
    return "未定：机制诊断尚未运行"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=paths.DGM / "evolve_state" / "state.json")
    ap.add_argument("--label", default=None, help="臂名（如 arm1 / arm2），写进标题")
    ap.add_argument("--out", type=Path, default=STATS / "tables.md")
    args = ap.parse_args()

    state = jload(args.state)
    transfer = jload(STATS / "transfer_matrix.json")
    diag = jload(STATS / "diagnosis.json")
    noise = jload(STATS / "noise_floor.json") or {}

    label = args.label or args.state.parent.name
    lines = [f"# DGM 技能进化 · 结果汇总（{label}）", ""]
    if noise:
        lines += [
            f"- 噪声下限：**{noise.get('noise_floor'):.4f}**（accept 门槛 "
            f"{2 * noise.get('noise_floor', 0):.4f}）",
            "",
        ]
    lines += [f"**分支判定：** {branch(state, transfer, diag)}", ""]
    lines += table_evolution(state)
    lines += table_transfer(transfer)
    lines += table_mechanism(diag)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
