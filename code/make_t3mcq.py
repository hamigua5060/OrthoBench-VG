#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T3 协议修正实验：MCQ 化（检验开放题答案塌缩是否被选项形式打破）。

设计（每题 4 选项，确定性）：
  A. GT 组合（正确答案）
  B. 模型先验组合 "23r-m/2.1;23u-e/7"（七列中 qwen 系 100%/97% 的塌缩答案）——每题必含，
     作为"先验探针"：若模型在该选项在场时仍选它而非 GT，证明其不看图。
  C/D. GT 的确定性变异干扰项（严重度±1 / 子型字母互换 m↔e / 段别 22↔23 / 去掉第二码），
     去重后补足 4 个不同选项。
字段: pair_id/subset/image_root/Options/AnswerLetter/prior_letter（先验探针字母）。
输出: derived/subsets/T3-mcq/annotations.jsonl (750 条) + 附加 manifest 说明。
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
LITE = paths.LITE
OUT = paths.SUBSETS / "T3-mcq"
PRIOR_COMBO = "23r-m/2.1;23u-e/7"

LETTERS = "ABCD"


def norm(s):
    return ";".join(p.strip().lower().replace(" ", "") for p in s.split(";") if p.strip())


def mutate(combo):
    """GT 组合的确定性变异，生成干扰项候选。"""
    outs = []
    codes = [c.strip() for c in combo.split(";")]
    # 1) 严重度 +1 / -1（对每码）
    for i, c in enumerate(codes):
        m = re.match(r"^(\d{2}[ru]?-[a-z]/)(\d)(?:\.(\d))?$", c)
        if m:
            for d in (1, -1):
                sev = int(m.group(2)) + d
                if 1 <= sev <= 9:
                    c2 = f"{m.group(1)}{sev}" + (f".{m.group(3)}" if m.group(3) else "")
                    outs.append(";".join(codes[:i] + [c2] + codes[i + 1:]))
    # 2) 子型字母互换 m<->e
    c0 = re.sub(r"([/\-])m/", r"\1e/", combo)
    if c0 != combo:
        outs.append(c0)
    # 3) 段别互换 22<->23
    c1 = combo.replace("22", "23", 1) if combo.startswith("22") else combo.replace("23", "22", 1)
    if c1 != combo:
        outs.append(c1)
    # 4) 去掉第二码（多码时）
    if len(codes) > 1:
        outs.append(codes[0])
    return outs


def build():
    recs = [json.loads(l) for l in (LITE / "annotations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t3 = [r for r in recs if r["Task"] == "T3"]
    out = []
    for r in t3:
        gt = norm(r["Answer"])
        prior = PRIOR_COMBO
        opts = [gt]
        if prior != gt:
            opts.append(prior)
        for cand in mutate(gt):
            c = norm(cand)
            if c not in opts and c != prior:
                opts.append(c)
            if len(opts) == 4:
                break
        # 兜底: 仍不足 4 时用 GT 众数/其他常见组合补
        for filler in ["23r-e/1", "23u-m/2.1", "23r-m/3.1;23u-e/1", "22r-d/1.1"]:
            if len(opts) >= 4:
                break
            if norm(filler) not in opts:
                opts.append(norm(filler))
        assert len(opts) == 4 and gt in opts and prior in opts, r["ID"]
        # 确定性打乱（按 ID 哈希, 与 build_subsets_v3.shuffled 一致的种子方式）
        import hashlib
        import random
        rng = random.Random(int(hashlib.md5((r["ID"] + "t3mcq").encode()).hexdigest()[:12], 16))
        order = list(range(4))
        rng.shuffle(order)
        options = [{"letter": LETTERS[i], "value": opts[j], "display": opts[j]} for i, j in enumerate(order)]
        ans_letter = next(o["letter"] for o in options if o["value"] == gt)
        prior_letter = next(o["letter"] for o in options if o["value"] == prior)
        rec = dict(r)
        # 题干改造: 移除开放题输出格式指令, 附加选项块
        q = r["Question"].replace('- Output the codes separated by "; " — codes only, no explanation.', "").rstrip()
        opt_lines = "\n".join(f"{o['letter']}. {o['display']}" for o in options)
        rec["Question"] = f"{q}\n\nOptions:\n{opt_lines}\nAnswer with the option letter only."
        rec.update({
            "pair_id": r["ID"], "subset": "T3-mcq", "image_root": "source",
            "ID": f"{r['ID']}__T3-mcq",
            "Options": options, "AnswerLetter": ans_letter, "prior_letter": prior_letter,
        })
        out.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "annotations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 位置均衡检查
    from collections import Counter
    dist = Counter(r["AnswerLetter"] for r in out)
    pdist = Counter(r["prior_letter"] for r in out)
    print(f"T3-mcq 生成 {len(out)} 条; GT字母分布 {dict(sorted(dist.items()))}; 先验字母分布 {dict(sorted(pdist.items()))}")
    print(f"先验==GT(单码即先验本身)的题数: {sum(1 for r in out if r['AnswerLetter']==r['prior_letter'])}")


if __name__ == "__main__":
    build()
