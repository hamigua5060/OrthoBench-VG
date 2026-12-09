#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 推理轨迹编码分析（实验计划 v3 §5 Phase D / v2 计划 D2）。

对思考轮记录做正则编码（v0 口径，无需 LLM），按任务分组汇总：
  V1 提及具体解剖位置/结构（视觉-空间指称）
  V2 描述影像形态特征（视觉-形态描述）
  K1 引用分类判据/编码规则（知识调用）
  R1 出现自我质疑/纠正
  E1 引用解剖先验/人群典型值（先验覆盖信号，POR 佐证）

输入记录的轨迹优先取 reasoning_content（eval_v3 落盘），
缺失时回落 raw_response（结论文本，v2 时代记录兼容口径）。

用法:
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
    """(轨迹文本, 口径)：reasoning_content 优先，缺失回落 raw_response。"""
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
    ap.add_argument("--run", required=True, help="思考轮记录 jsonl")
    ap.add_argument("--n-sample", type=int, default=None, help="抽样条数(默认全量)")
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

    lines = [f"# 推理轨迹编码汇总（{args.run}, n={len(coded)}）", "",
             "| 任务 | n | " + " | ".join(d.split("_")[0] for d in dims) + " | 平均句数 | 轨迹来源 |",
             "|---|---|" + "---|" * (len(dims) + 2)]
    for t, cs in sorted(by_task.items()):
        n = len(cs)
        rates = [f"{sum(c[d] for c in cs) / n:.1%}" for d in dims]
        src = Counter(c["trace_source"] for c in cs).most_common(1)[0][0]
        avg_sent = sum(c["n_sentences"] for c in cs) / n
        lines.append(f"| {t} | {n} | " + " | ".join(rates) + f" | {avg_sent:.0f} | {src} |")
    lines += ["", "## 维度定义", ""]
    lines += [
        "- V1_anatomical_reference: 提及具体解剖位置/结构词",
        "- V2_morphology_description: 描述影像形态特征词",
        "- K1_criteria_citation: 引用分类判据/编码规则",
        "- R1_self_correction: 自我质疑/纠正标记",
        "- E1_prior_override: 解剖先验/人群典型值引用（POR 佐证）",
        "- visual_any: V1 或 V2 任一命中",
        "",
        "## 预期形态（计划 §1.2）",
        "- 决策类（T1/T4）K1 高而 visual_any 相对低；感知/计数类（T2/T5）若 visual_any 也低，",
        "  支持“推理没在看图”；E1 在 T5/T6 升高则佐证先验覆盖。",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n-> {OUT / 'coded.jsonl'} / {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
