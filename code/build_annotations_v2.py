#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 of the data build: OrthoBench-VG-unified (v1) -> OrthoBench-VG-unified-v2.

Rewrites the annotation layer only (images are referenced, not copied):

- T3        question carries the AO PCCF definitions and the closed code list;
            ground-truth codes are normalised (typo correction)
- T4-Genant items whose subject has a full vertebra list in T5 Grounding become
            ordinal-position questions; the rest keep the named-vertebra question
            (Metadata.variant records which)
- T5        counting question uses "visible" wording (matches GT = segmented
            count); level questions get a sacrum-anchoring hint
- others    passed through; Image paths become ../OrthoBench-VG-unified/images/...

The T3 prompt template is the variant-3 template of the original
eval_t3_guided.py, copied verbatim.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import eval_qwen3vl as E

BUILD = Path(__file__).resolve().parent.parent / "build"

VN = {**{i: f"C{i}" for i in range(1, 8)},
      **{i + 7: f"T{i}" for i in range(1, 13)},
      **{i + 19: f"L{i}" for i in range(1, 7)},
      28: "T13"}
VL = {v: k for k, v in VN.items()}

T5_COUNT_Q = ("How many vertebrae are visible (even partially) in this sagittal CT view? "
              "A vertebra counts if any part of its body appears in the image; "
              "do not count vertebrae that are entirely absent.")
T5_ANCHOR = (" Use the sacrum (the fused bone at the caudal end) as the caudal reference when visible, "
             "and count conservatively step by step from a reliable anchor.")

GENANT_DEF = (" Genant grades: 0 = normal; 1 (mild) = about 20-25% height loss; "
              "2 (moderate) = about 25-40%; 3 (severe) = more than 40% height loss "
              "(compare the vertebra with adjacent ones). "
              "Answer with the grade number only (0-3).")



def closed_codes(v1: Path) -> list[str]:
    cnt = Counter()
    with open(v1 / "annotations.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["Task"] == "T3":
                for c in E.gt_ao_codes(r["Answer"]):
                    cnt[c] += 1
    # side-less codes mean "side unspecified" in the source labels; the model is
    # asked to code each bone, so side-less forms are not offered
    return [c for c, _ in cnt.most_common() if not re.match(r"^\d{2}-", c)]


def build_guided_prompt(question: str, codes: list[str]) -> str:
    codes_upper = ", ".join(c.upper() for c in codes)
    return f"""{question}

Use the AO Pediatric Comprehensive Classification of Long-Bone Fractures (AO PCCF)
below — the coding scheme of this benchmark (GRAZPEDWRI-DX).

Code format: [segment][side]-[location/subtype][.severity]
- Segment: 22 = forearm shaft (diaphyseal) segment; 23 = distal forearm segment.
- Side: r = radius, u = ulna — ALWAYS code radius and ulna separately, each with
  its own side letter.
- Location / subtype definitions:
  * D = diaphysis (mid-shaft); the number after "/" grades the fracture pattern
    from incomplete/bowing toward complete and complex (larger = more severe).
  * M/2 = incomplete metaphyseal fracture (torus / buckle / greenstick);
    M/3 = complete metaphyseal fracture.
  * E/1 = Salter-Harris I (epiphysiolysis);
    E/2 = Salter-Harris II (with metaphyseal wedge);
    E/3 = Salter-Harris III; E/4 = Salter-Harris IV;
    E/5 = two-plane (Tillaux) fracture;
    E/7 = avulsion fracture (e.g., ulnar styloid tip);
    E/8 = flake / chondral fracture.
- The ".1" severity suffix (as in M/2.1, E/2.1) is part of the code — copy it
  exactly as it appears in the list below.
- Special codes for associated injuries: 72B(b), 72B(c), 76.2.A, 77.1.1A.

Valid codes (choose ONLY from this list):
{codes_upper}

Rules:
- Code EVERY visible fracture: one code per fractured bone, radius first, then ulna.
- Typical pairing: a distal-radius metaphyseal fracture plus a small ulnar styloid
  avulsion is two codes, e.g. "23R-M/2.1; 23U-E/7".
- Output the codes separated by "; " — codes only, no explanation."""


def load_all(v1: Path):
    recs = [json.loads(l) for l in open(v1 / "annotations.jsonl", encoding="utf-8")]
    t5_labels_by_subject = {}
    for r in recs:
        if r["Task"] == "T5":
            cents = (r.get("Grounding") or {}).get("centroids") or []
            t5_labels_by_subject.setdefault(
                r["SourceID"].split("_")[0], sorted(int(c["label"]) for c in cents))
    return recs, t5_labels_by_subject


def rewrite(rec: dict, labels_by_subject: dict) -> dict:
    r = dict(rec)
    r["Image"] = "../OrthoBench-VG-unified/" + rec["Image"]
    md = dict(rec.get("Metadata") or {})
    task = rec["Task"]

    if task == "T3":
        r["Question"] = build_guided_prompt(rec["Question"], T3_CODES)
        r["Answer"] = "; ".join(E.gt_ao_codes(rec["Answer"]))
        md["variant"] = "guided_pccf"
    elif task == "T4" and rec["Dataset"] == "VerSe-Genant":
        subj = rec["SourceID"].split("_")[0]
        vert = (rec.get("Grounding") or {}).get("vertebra")
        labels = labels_by_subject.get(subj)
        lab = VL.get(vert)
        if labels and lab in labels:
            idx = labels.index(lab)
            n_cran, n_caud = idx + 1, len(labels) - idx
            if n_cran <= n_caud:
                n, end = n_cran, "top"
            else:
                n, end = n_caud, "bottom"
            r["Question"] = (f"What is the Genant compression-fracture grade (0-3) of the {n}th vertebra "
                             f"from the {end} of this view? Count every visible vertebral body "
                             f"(a body that is even partially visible counts).") + GENANT_DEF
            g = dict(rec.get("Grounding") or {})
            g["ordinal"] = {"from_cranial": n_cran, "from_caudal": n_caud,
                            "visible_count": len(labels)}
            r["Grounding"] = g
            md["variant"] = "ordinal"
        else:
            md["variant"] = "named"
    elif task == "T5":
        if rec["AnswerType"] == "integer":
            r["Question"] = T5_COUNT_Q
            md["variant"] = "visible"
        else:
            r["Question"] = rec["Question"] + T5_ANCHOR
            md["variant"] = "anchored"
    else:
        md["variant"] = "original"
    r["Metadata"] = md
    return r


def main():
    global T3_CODES
    ap = argparse.ArgumentParser(description="Build OrthoBench-VG-unified-v2 annotations from v1.")
    ap.add_argument("--v1", type=Path, default=BUILD / "OrthoBench-VG-unified")
    ap.add_argument("--output", type=Path, default=None,
                    help="default: sibling folder OrthoBench-VG-unified-v2 next to --v1")
    args = ap.parse_args()
    v1 = args.v1.resolve()
    v2 = (args.output or v1.parent / "OrthoBench-VG-unified-v2").resolve()
    T3_CODES = closed_codes(v1)
    recs, labels_by_subject = load_all(v1)
    v2.mkdir(parents=True, exist_ok=True)
    out = v2 / "annotations.jsonl"
    n_variant = Counter()
    with open(out, "w", encoding="utf-8") as f:
        for rec in recs:
            r = rewrite(rec, labels_by_subject)
            n_variant[(r["Task"], r["Metadata"].get("variant"))] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out, len(recs), "records")
    for k, v in sorted(n_variant.items()):
        print(" ", k, v)
    miss = sum(1 for r in recs[:200] if not (v2 / ("../OrthoBench-VG-unified/" + r["Image"])).exists())
    print("missing images among first 200:", miss)


if __name__ == "__main__":
    main()
