#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T3 protocol check: multiple-choice version (does the option format break the answer collapse of the open question?).

Design (4 options per item, deterministic):
  A. the GT combination (correct answer)
  B. the prior combination "23r-m/2.1;23u-e/7" (the collapsed answer of the qwen columns, 100%/97%), included in every item
     as a prior probe: if a model picks it over the GT while both are offered, it is not using the image.
  C/D. deterministic GT variants as distractors (severity ±1 / subtype letter swap m↔e / segment 22↔23 / drop the second code),
     de-duplicated and topped up to 4 distinct options.
Fields: pair_id/subset/image_root/Options/AnswerLetter/prior_letter (letter of the prior probe).
Output: derived/subsets/T3-mcq/annotations.jsonl (750 items) + a manifest entry.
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
    """Deterministic variants of the GT combination as distractor candidates."""
    outs = []
    codes = [c.strip() for c in combo.split(";")]
    # 1) severity +1 / -1 (for each code)
    for i, c in enumerate(codes):
        m = re.match(r"^(\d{2}[ru]?-[a-z]/)(\d)(?:\.(\d))?$", c)
        if m:
            for d in (1, -1):
                sev = int(m.group(2)) + d
                if 1 <= sev <= 9:
                    c2 = f"{m.group(1)}{sev}" + (f".{m.group(3)}" if m.group(3) else "")
                    outs.append(";".join(codes[:i] + [c2] + codes[i + 1:]))
    # 2) subtype letter swap m<->e
    c0 = re.sub(r"([/\-])m/", r"\1e/", combo)
    if c0 != combo:
        outs.append(c0)
    # 3) segment swap 22<->23
    c1 = combo.replace("22", "23", 1) if combo.startswith("22") else combo.replace("23", "22", 1)
    if c1 != combo:
        outs.append(c1)
    # 4) drop the second code (multi-code items)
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
        # fallback: if still fewer than 4, top up with the modal GT / other common combinations
        for filler in ["23r-e/1", "23u-m/2.1", "23r-m/3.1;23u-e/1", "22r-d/1.1"]:
            if len(opts) >= 4:
                break
            if norm(filler) not in opts:
                opts.append(norm(filler))
        assert len(opts) == 4 and gt in opts and prior in opts, r["ID"]
        # deterministic shuffle (by ID hash, same seeding as build_subsets_v3.shuffled)
        import hashlib
        import random
        rng = random.Random(int(hashlib.md5((r["ID"] + "t3mcq").encode()).hexdigest()[:12], 16))
        order = list(range(4))
        rng.shuffle(order)
        options = [{"letter": LETTERS[i], "value": opts[j], "display": opts[j]} for i, j in enumerate(order)]
        ans_letter = next(o["letter"] for o in options if o["value"] == gt)
        prior_letter = next(o["letter"] for o in options if o["value"] == prior)
        rec = dict(r)
        # question rewrite: remove the open-question output instruction and append the option block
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
    # position balance check
    from collections import Counter
    dist = Counter(r["AnswerLetter"] for r in out)
    pdist = Counter(r["prior_letter"] for r in out)
    print(f"T3-mcq: {len(out)} items; GT letter distribution {dict(sorted(dist.items()))}; prior letter distribution {dict(sorted(pdist.items()))}")
    print(f"items where prior == GT (the GT is the prior itself): {sum(1 for r in out if r['AnswerLetter']==r['prior_letter'])}")


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    build()
