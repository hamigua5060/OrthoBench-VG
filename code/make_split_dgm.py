#!/usr/bin/env python3
"""DGM 技能进化用的分组切分：evolve-dev / evolve-val / held-out test。

按患者/检查分组，组不跨集（lite 里的同一患者不能既在 dev 又在 test）。
分配由 group key 的 sha256 决定，与任何模型结果无关，因此可在跑之前冻结进预设协议。

用法:
  python make_split_dgm.py --dry-run     # 只看分布
  python make_split_dgm.py               # 写 splits_dgm/
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
DEFAULT_LITE = paths.LITE
OUT_DIR = paths.DGM / "splits_dgm"

# 目标占比：dev 600 / val 900 / test 3,131（lite 4,631）
DEV_FRAC = 600 / 4631
VAL_FRAC = 900 / 4631
BUCKETS = 100_000
DEV_MAX = int(DEV_FRAC * BUCKETS)
VAL_MAX = DEV_MAX + int(VAL_FRAC * BUCKETS)

RE_SUB = re.compile(r"(sub-[A-Za-z0-9]+)")
RE_PATIENT = re.compile(r"(patient\d+)")
RE_STUDY = re.compile(r"(study\d+_[a-z]+)")
RE_LEADING_DIGITS = re.compile(r"(\d{5,})")


def group_key(rec: dict) -> str:
    """返回 (数据集, 患者/检查标识)。同一组的行必须整体进同一个 split。"""
    ds = rec.get("Dataset", "unknown")
    src = rec.get("Source") or {}

    if ds == "MURA":
        p = src.get("path", "")
        pat = RE_PATIENT.search(p)
        study = RE_STUDY.search(p)
        part = p.split("XR_")[1].split("\\")[0] if "XR_" in p else ""
        if pat:
            return f"MURA::{part}::{pat.group(1)}::{study.group(1) if study else ''}"

    elif ds == "GRAZPEDWRI-DX":
        entry = src.get("entry", "")
        # 形如 5072_0507304147_02_WRI-L1_M014.png：前两段唯一标识一次检查
        parts = entry.split("_")
        if len(parts) >= 2:
            return f"GRAZPEDWRI::{parts[0]}_{parts[1]}"
        return f"GRAZPEDWRI::{entry}"

    elif ds == "OAI-KL":
        p = src.get("path", "")
        stem = p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        m = RE_LEADING_DIGITS.search(stem)
        if m:
            return f"OAI::{m.group(1)}"
        return f"OAI::{stem}"

    elif ds in ("VerSe", "VerSe-Genant"):
        p = src.get("path", "")
        m = RE_SUB.search(p)
        if m:
            return f"VERSE::{m.group(1)}"

    elif ds == "RSNA Pediatric Bone Age":
        p = src.get("path", "")
        stem = p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        return f"RSNA::{stem}"

    # 兜底：整条路径当组，保证绝不跨集
    return f"{ds}::{src.get('path') or src.get('entry') or rec.get('ID')}"


def bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) % BUCKETS


def split_of(key: str) -> str:
    b = bucket(key)
    if b < DEV_MAX:
        return "dev"
    if b < VAL_MAX:
        return "val"
    return "test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lite", default=str(DEFAULT_LITE))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ann = Path(args.lite) / "annotations.jsonl"
    if not ann.exists():
        sys.exit(f"找不到 {ann}")

    rows = [json.loads(line) for line in ann.open(encoding="utf-8") if line.strip()]
    print(f"读入 {len(rows)} 条")

    per_split: dict[str, list[dict]] = collections.defaultdict(list)
    group_to_split: dict[str, str] = {}
    group_ds: dict[str, str] = {}
    leaked = 0

    for r in rows:
        g = group_key(r)
        s = group_to_split.setdefault(g, split_of(g))
        if s != split_of(g):
            leaked += 1
        group_ds[g] = r.get("Dataset", "?")
        per_split[s].append(r)

    task_order = ["T1", "T2", "T3", "T4", "T5", "T6"]
    print(f"\n组数 {len(group_to_split)}；跨集冲突 {leaked}（应为 0）")

    print("\n=== 总量 ===")
    for s in ("dev", "val", "test"):
        print(f"{s:5s} {len(per_split[s]):5d} 条")

    print("\n=== 每任务分布（条数 / 该任务占比）===")
    header = f"{'task':6s} " + " ".join(f"{s:>18s}" for s in ("dev", "val", "test"))
    print(header)
    task_tot = collections.Counter(r["Task"] for r in rows)
    for t in task_order:
        cells = []
        for s in ("dev", "val", "test"):
            n = sum(1 for r in per_split[s] if r["Task"] == t)
            cells.append(f"{n:5d} ({n / task_tot[t]:5.1%})")
        print(f"{t:6s} " + " ".join(f"{c:>18s}" for c in cells))

    print("\n=== 每数据集分布 ===")
    ds_tot = collections.Counter(r["Dataset"] for r in rows)
    ds_split = collections.defaultdict(collections.Counter)
    for s, rs in per_split.items():
        for r in rs:
            ds_split[r["Dataset"]][s] += 1
    for ds, n in ds_tot.most_common():
        c = ds_split[ds]
        print(
            f"{ds:28s} n={n:5d}  dev={c['dev']:4d} val={c['val']:4d} test={c['test']:4d}"
        )

    # 泄漏自检：任何组只能出现在一个 split
    seen = collections.defaultdict(set)
    for s, rs in per_split.items():
        for r in rs:
            seen[group_key(r)].add(s)
    multi = [g for g, ss in seen.items() if len(ss) > 1]
    print(f"\n泄漏自检：跨 split 的组 {len(multi)} 个（必须为 0）")
    if multi:
        print("  例:", multi[:5])
        return 1

    if args.dry_run:
        print("\n(--dry-run，未写文件)")
        return 0

    OUT_DIR.mkdir(exist_ok=True)
    manifest = {
        "source": str(ann),
        "n_rows": len(rows),
        "buckets": BUCKETS,
        "dev_max": DEV_MAX,
        "val_max": VAL_MAX,
        "hash": "sha256(group)[:16] % buckets",
        "splits": {},
    }
    for s in ("dev", "val", "test"):
        p = OUT_DIR / f"{s}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in per_split[s]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest["splits"][s] = {
            "file": p.name,
            "n": len(per_split[s]),
            "sha256": h,
            "n_groups": len({group_key(r) for r in per_split[s]}),
        }
        print(f"写出 {p}  n={len(per_split[s])}  sha256={h[:16]}…")

    mp = OUT_DIR / "split_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
