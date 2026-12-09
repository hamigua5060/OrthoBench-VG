#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 coding of reasoning traces.

Codes the records of a thinking run with regular expressions (v0 definition, no LLM needed) and summarises by task:
  V1 mentions a specific anatomical location / structure (visuo-spatial reference)
  V2 describes image morphology (visual-morphological description)
  K1 cites classification criteria / coding rules (knowledge recall)
  R1 self-questioning / self-correction
  E1 cites an anatomical prior / population typical value (prior-override signal, supports POR)

The trace is taken from reasoning_content (saved by eval_v3) when present,
otherwise from raw_response (the reply text, for compatibility with v2 records).

Usage:
  python trace_analysis_v3.py --run records/qwen3-vl-flash-thinking.jsonl
  python trace_analysis_v3.py --run records/<column>/records/S0-main-thinking.jsonl --n-sample 200
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "v3_trace"
SEED = 42

CODEBOOK = {
    "V1_anatomical_reference": re.compile(
        r"\b(distal|proximal|radial|ulnar|dorsal|volar|palmar|lateral|medial|"
        r"cortical|metaphys\w*|diaphys\w*|epiphys\w*|phalan\w*|carpal|metacarpal|"
        r"radius|ulna|humerus|scaphoid|lunate|vertebra\w*|sacrum|sacral|endplate|"
        r"outer|inner|upper|lower|left|right|top|bottom|quadrant|border(?:ing)?)\b", re.I),
    "V2_morphology_description": re.compile(
        r"\b(fracture line|cortical break|break in cortex|sclerosis|sclerotic|joint space|"
        r"osteophyte\w*|angulation|displaced?|displacement|buckl\w+|callus|collapse[ds]?|"
        r"wedge[sd]?|wedging|endplate|cortical irregularity|lucent line|sclerosis margin|"
        r"overlapping bones|swelling|soft tissue|alignment|genu varum|genu valgum)\b", re.I),
    "K1_criteria_citation": re.compile(
        r"\b(according to|criteria|classification|classif\w+|defined as|by definition|"
        r"requires|grade \d\s+(?:is|requires|indicates)|PCCF|AO/OTA|AO Pediatric|"
        r"Kellgren|KL grade|Genant|Salter)\b", re.I),
    "R1_self_correction": re.compile(
        r"\b(wait|let me reconsider|on second thought|re-examin\w+|correction:|"
        r"however, (?:re|upon) (?:looking|reflection)|actually,|hmm,)\b", re.I),
    "E1_prior_override": re.compile(
        r"\b(presacral|typically|normally there are|in adults|anatomic\w* (?:normal|typical)|"
        r"average bone age|expected (?:value|age)|population (?:average|mean)|"
        r"most (?:people|patients)|standard (?:value|count)|24 (?:vertebrae|bones)|"
        r"33 vertebrae)\b", re.I),
}


def trace_text(rec: dict) -> tuple:
    """(trace text, source): reasoning_content first, raw_response if it is missing."""
    if rec.get("reasoning_content"):
        return rec["reasoning_content"], "reasoning_content"
    return rec.get("raw_response") or "", "raw_response_fallback"


def code_record(rec: dict) -> dict:
    text, source = trace_text(rec)
    hits = {k: bool(p.search(text)) for k, p in CODEBOOK.items()}
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return {
        "id": rec["id"], "task": rec["task"], "answer_type": rec.get("answer_type"),
        "trace_source": source, "trace_chars": len(text),
        "n_sentences": len(sentences),
        **hits,
        "visual_any": hits["V1_anatomical_reference"] or hits["V2_morphology_description"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="records jsonl of a thinking run")
    ap.add_argument("--n-sample", type=int, default=None, help="number of items to sample (default: all)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    records = []
    for line in Path(args.run).read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    records = [r for r in records if r.get("raw_response") is not None or r.get("reasoning_content")]
    if args.n_sample and args.n_sample < len(records):
        records = random.Random(args.seed).sample(records, args.n_sample)

    coded = [code_record(r) for r in records]
    OUT.mkdir(exist_ok=True)
    with (OUT / "coded.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in coded:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    dims = list(CODEBOOK) + ["visual_any"]
    by_task = defaultdict(list)
    for c in coded:
        by_task[c["task"]].append(c)

    lines = [f"# Reasoning-trace coding summary ({args.run}, n={len(coded)})", "",
             "| Task | n | " + " | ".join(d.split("_")[0] for d in dims) + " | Mean sentences | Trace source |",
             "|---|---|" + "---|" * (len(dims) + 2)]
    for t, cs in sorted(by_task.items()):
        n = len(cs)
        rates = [f"{sum(c[d] for c in cs) / n:.1%}" for d in dims]
        src = Counter(c["trace_source"] for c in cs).most_common(1)[0][0]
        avg_sent = sum(c["n_sentences"] for c in cs) / n
        lines.append(f"| {t} | {n} | " + " | ".join(rates) + f" | {avg_sent:.0f} | {src} |")
    lines += ["", "## Dimensions", ""]
    lines += [
        "- V1_anatomical_reference: mentions a specific anatomical location / structure",
        "- V2_morphology_description: describes image morphology",
        "- K1_criteria_citation: cites classification criteria / coding rules",
        "- R1_self_correction: self-questioning / correction markers",
        "- E1_prior_override: cites an anatomical prior / population typical value (supports POR)",
        "- visual_any: V1 or V2 present",
        "",
        "## Expected pattern",
        "- Decision tasks (T1/T4): high K1 and relatively low visual_any; if visual_any is also low on perception / counting tasks (T2/T5),",
        "  that supports reasoning that does not use the image; higher E1 on T5/T6 supports prior override.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n-> {OUT / 'coded.jsonl'} / {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
