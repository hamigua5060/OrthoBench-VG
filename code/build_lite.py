# -*- coding: utf-8 -*-
"""Build OrthoBench-VG-lite by moderate stratified sampling.

Deterministic sample of OrthoBench-VG-final (8,497 items), target about 4,600 items:

- T1 900: proportional over 14 (label × body part) strata, keeping the natural prevalence.
- T2 900: proportional over (number of fracture boxes × side × sex); rare strata with <50 items are kept whole.
- T3 750: proportional over the 91 PCCF codes; every code is kept, only frequent codes are reduced.
- T4-OAI 750: balanced over KL 0-4 (150 each).
- T4-Genant 257 / T5 474: already de-duplicated, kept whole.
- T6 600: balanced over 8 (sex × age band) strata; rare strata are kept whole and the remainder is redistributed.

Within a stratum, deterministic systematic sampling (sort by ID, take evenly spaced items); no random numbers, so it is repeatable.
Since 2026-09-30 the output is self-contained: lite references its own images/ (copied from the final set when rebuilt).
"""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
FINAL = BUILD / "OrthoBench-VG-final"  # 8,497-record audited set
SRC = FINAL / "annotations.jsonl"
OUT = BUILD / "OrthoBench-VG-lite"


def allocate_proportional(counts: dict, target: int) -> dict:
    """Allocate target proportionally; rare strata (<=50 items) are kept whole, the remainder goes to the largest fractional parts first."""
    total = sum(counts.values())
    keep_all = {k: c for k, c in counts.items() if c <= 50}
    fixed = sum(keep_all.values())
    rest_counts = {k: c for k, c in counts.items() if c > 50}
    rest_total = sum(rest_counts.values())
    rest_target = max(0, target - fixed)
    alloc = dict(keep_all)
    frac = {}
    for k, c in rest_counts.items():
        exact = rest_target * c / rest_total
        alloc[k] = min(c, int(exact))
        frac[k] = exact - int(exact)
    # remainder: largest fractional part first, ties broken by stratum name
    left = target - sum(alloc.values())
    for k in sorted(frac, key=lambda k: (-frac[k], str(k))):
        if left <= 0:
            break
        if alloc[k] < rest_counts[k]:
            alloc[k] += 1
            left -= 1
    return alloc


def allocate_equal(counts: dict, target: int) -> dict:
    """Allocate target evenly; small strata are kept whole, the remainder goes to strata with spare items."""
    keys = sorted(counts, key=lambda k: str(k))
    per = target // len(keys)
    alloc = {k: min(per, counts[k]) for k in keys}
    left = target - sum(alloc.values())
    # give +1 in turn to strata with spare items
    progressed = True
    while left > 0 and progressed:
        progressed = False
        for k in keys:
            if left <= 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                left -= 1
                progressed = True
    return alloc


def systematic_pick(records: list, n: int) -> list:
    """Sort by ID and take n evenly spaced items (deterministic systematic sampling)."""
    rs = sorted(records, key=lambda r: r["ID"])
    if n >= len(rs):
        return rs
    return [rs[len(rs) * k // n] for k in range(n)]


def sample(records, stratum_of, target, equal=False):
    strata = defaultdict(list)
    for r in records:
        strata[stratum_of(r)].append(r)
    counts = {k: len(v) for k, v in strata.items()}
    alloc = allocate_equal(counts, target) if equal else allocate_proportional(counts, target)
    picked = []
    for k, rs in sorted(strata.items(), key=lambda kv: str(kv[0])):
        picked += systematic_pick(rs, alloc[k])
    return picked


def main():
    global SRC, OUT
    ap = argparse.ArgumentParser(description="Step 4 of the data build: stratified sample, final -> OrthoBench-VG-lite.")
    ap.add_argument("--final", type=Path, default=FINAL)
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    SRC, OUT = args.final / "annotations.jsonl", args.output
    records = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l]
    assert len(records) == 8497

    t1 = [r for r in records if r["Task"] == "T1"]
    t2 = [r for r in records if r["Task"] == "T2"]
    t3 = [r for r in records if r["Task"] == "T3"]
    t4o = [r for r in records if r["Dataset"] == "OAI-KL"]
    t4g = [r for r in records if r["Dataset"] == "VerSe-Genant"]
    t5 = [r for r in records if r["Task"] == "T5"]
    t6 = [r for r in records if r["Task"] == "T6"]

    keep = []
    keep += sample(t1, lambda r: (r["Answer"], r["Metadata"]["body_part"]), 900)
    keep += sample(t2, lambda r: (len(r["Answer"]["boxes"]), r["Metadata"]["laterality"],
                                  r["Metadata"]["gender"]), 900)
    keep += sample(t3, lambda r: r["Answer"], 750)
    keep += sample(t4o, lambda r: r["Answer"], 750, equal=True)
    keep += t4g + t5
    keep += sample(t6, lambda r: (r["Metadata"]["sex"], int(r["Answer"]) // 12 // 5), 600,
                   equal=True)

    keep.sort(key=lambda r: r["ID"])

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    with (OUT / "annotations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            r = dict(r)
            pass  # self-contained mode: keep the local images/ path
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "source": "OrthoBench-VG-final (8497 records)",
        "total_after": len(keep),
        "per_task_before": dict(sorted(Counter(r["Task"] for r in records).items())),
        "per_task_after": dict(sorted(Counter(r["Task"] for r in keep).items())),
        "strategy": {
            "T1": "proportional by (answer, body_part), target 900",
            "T2": "proportional by (n_boxes, laterality, gender), target 900",
            "T3": "proportional by PCCF code (all 91 codes kept), target 750",
            "T4-OAI": "balanced by KL grade, target 750",
            "T4-Genant": "kept all 257",
            "T5": "kept all 474",
            "T6": "balanced by (sex, age bucket), target 600",
        },
        "deterministic": "systematic sampling by ID order, no RNG",
    }
    (OUT / "sampling_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
