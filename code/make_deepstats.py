#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Further statistics for the paper (between- and within-model analyses beyond Table 2):

  A. T1 pairwise exact McNemar matrix (7×7)
  B. T4 QWK pairwise paired-bootstrap differences (21 pairs × 2,000 resamples; significant if the CI excludes 0)
  C. Answer collapse: share of the most frequent answer per model and task
  D. Prior override rate (POR):
     T5 count = P(prediction ≥23 and GT ≤20)   (anatomical prior 24-26; most GT values are ≤20)
     T6 bone age = P(prediction within GT mean ±12 months and GT outside that band)
  E. T6 median / mean prediction vs GT mean (direction of prior anchoring)

Output: derived/stats/deep_stats.json + deep_stats.md
Data: records/{model}/records/OrthoBench-VG-lite-base.jsonl (seven columns, non-thinking, parser v3.2)
"""
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
from stats_v3 import mcnemar_exact, quadratic_weighted_kappa  # noqa: E402

RUNS = paths.RUNS
N_BOOT = 2000
SEED = 42

MODELS = [
    "qwen3-vl-flash", "qwen3-vl-plus", "glm-4.6v", "glm-4.5v",
    "ernie-4.5-turbo-vl", "deepseek-flash", "ling-3.0-flash-vl",
]


def load(model):
    out, bad = [], 0
    for l in (RUNS / model / "records" / "OrthoBench-VG-lite-base.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except Exception:  # noqa: BLE001
            bad += 1
    return out


def by_task(recs):
    d = {}
    for r in recs:
        if r.get("score") is not None:
            d.setdefault(r["task"], {})[r["id"]] = r
    return d


def qwk_of(pairs):
    return quadratic_weighted_kappa(pairs)


def main():
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    data = {m: by_task(load(m)) for m in MODELS}
    res = {"models": MODELS}

    # ---------- A. T1 pairwise McNemar ----------
    t1 = {m: data[m].get("T1", {}) for m in MODELS}
    t1_exact = {m: {i: r["score"]["exact"] for i, r in t1[m].items()} for m in MODELS}
    mat = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            ids = sorted(set(t1_exact[a]) & set(t1_exact[b]))
            va = [t1_exact[a][k] for k in ids]
            vb = [t1_exact[b][k] for k in ids]
            t = mcnemar_exact(sum(1 for x, y in zip(va, vb) if x > y),
                              sum(1 for x, y in zip(va, vb) if x < y))
            mat[f"{a}|{b}"] = {"p": t["p_value"], "b_only_a": t["b_only_a_correct"], "c_only_b": t["c_only_b_correct"]}
    res["T1_pairwise_mcnemar"] = mat

    # ---------- B. T4 QWK pairwise paired bootstrap ----------
    t4 = {m: [(int(r["gt_answer"]), r["parsed_answer"]) for r in data[m].get("T4", {}).values()
              if isinstance(r.get("parsed_answer"), int)] for m in MODELS}
    t4_by_id = {m: {i: (int(r["gt_answer"]), r["parsed_answer"]) for i, r in data[m].get("T4", {}).items()
                    if isinstance(r.get("parsed_answer"), int)} for m in MODELS}
    qwk_point = {m: round(qwk_of(t4[m]), 4) for m in MODELS}
    qmat = {}
    rng = random.Random(SEED)
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            ids = sorted(set(t4_by_id[a]) & set(t4_by_id[b]))
            pa = [t4_by_id[a][k] for k in ids]
            pb = [t4_by_id[b][k] for k in ids]
            diff0 = qwk_of(pa) - qwk_of(pb)
            n = len(ids)
            diffs = []
            for _ in range(N_BOOT):
                idx = [rng.randrange(n) for _ in range(n)]
                da = qwk_of([pa[k] for k in idx])
                db = qwk_of([pb[k] for k in idx])
                if da is not None and db is not None:
                    diffs.append(da - db)
            diffs.sort()
            lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
            qmat[f"{a}|{b}"] = {"diff": round(diff0, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                "significant": not (lo <= 0 <= hi)}
    res["T4_qwk_point"] = qwk_point
    res["T4_qwk_pairwise"] = qmat

    # ---------- C. collapse ----------
    collapse = {}
    for m in MODELS:
        recs = load(m)
        cm = {}
        for t in ["T1", "T3", "T4", "T5", "T6"]:
            vals = [json.dumps(r.get("parsed_answer"), ensure_ascii=False)
                    for r in recs if r["task"] == t and r.get("parsed_answer") is not None]
            if vals:
                top, cnt = Counter(vals).most_common(1)[0]
                cm[t] = {"top": top.strip('"'), "share": round(cnt / len(vals), 3), "n": len(vals)}
        collapse[m] = cm
    res["collapse_rate"] = collapse

    # ---------- D. POR ----------
    por = {}
    for m in MODELS:
        t5 = [r for r in data[m].get("T5", {}).values()
              if r["answer_type"] == "integer" and isinstance(r.get("parsed_answer"), int)]
        gt_ok = [r for r in t5 if int(r["gt_answer"]) <= 20]
        n_prior5 = sum(1 for r in gt_ok if r["parsed_answer"] >= 23)
        t6 = [r for r in data[m].get("T6", {}).values() if r.get("parsed_answer") is not None]
        g6 = [float(r["gt_answer"]) for r in t6]
        mu = sum(g6) / len(g6)
        band = [mu - 12, mu + 12]
        outside = [r for r in t6 if not (band[0] <= float(r["gt_answer"]) <= band[1])]
        n_prior6 = sum(1 for r in outside if band[0] <= float(r["parsed_answer"]) <= band[1])
        p6 = [float(r["parsed_answer"]) for r in t6]
        por[m] = {
            "T5_prior_rate": round(n_prior5 / len(gt_ok), 4) if gt_ok else None,
            "T5_n_eligible": len(gt_ok),
            "T6_band": [round(band[0], 1), round(band[1], 1)],
            "T6_prior_rate": round(n_prior6 / len(outside), 4) if outside else None,
            "T6_n_eligible": len(outside),
            "T6_pred_median": round(statistics.median(p6), 1),
            "T6_pred_mean": round(statistics.mean(p6), 1),
            "T6_gt_mean": round(mu, 1),
        }
    res["POR"] = por

    # ---------- output ----------
    out_dir = paths.STATS
    out_dir.mkdir(exist_ok=True)
    (out_dir / "deep_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    L = ["# Further statistics (companion to Table 2)", ""]
    L.append("## A. T1 pairwise McNemar (p value; <0.05 = significant difference)")
    L.append("")
    L.append("| Pair | p | only A correct / only B correct |")
    L.append("|---|---|---|")
    sig = [(k, v) for k, v in mat.items() if v["p"] < 0.05]
    for k, v in sorted(mat.items(), key=lambda kv: kv[1]["p"])[:8]:
        a, b = k.split("|")
        L.append(f"| {a} vs {b} | {v['p']:.4g} | {v['b_only_a']}/{v['c_only_b']} |")
    L.append(f"\nSignificant pairs (p<0.05): {len(sig)}/21.")
    L.append("")
    L.append("## B. T4 QWK pairwise differences (bootstrap 2,000; significant = CI excludes 0)")
    L.append("")
    L.append("| Pair | QWK difference | CI95 | Significant |")
    L.append("|---|---|---|---|")
    nsig = 0
    for k, v in sorted(qmat.items(), key=lambda kv: -abs(kv[1]["diff"])):
        a, b = k.split("|")
        if v["significant"]:
            nsig += 1
        L.append(f"| {a} vs {b} | {v['diff']:+.3f} | [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] | {'✓' if v['significant'] else ''} |")
    L.append(f"\nSignificant pairs: {nsig}/21.")
    L.append("")
    L.append("## C. Collapse (share of the most frequent answer)")
    L.append("")
    L.append("| Model | T1 | T3 | T4 | T5 | T6 |")
    L.append("|---|---|---|---|---|---|")
    for m in MODELS:
        c = collapse[m]
        cells = []
        for t in ["T1", "T3", "T4", "T5", "T6"]:
            d = c.get(t)
            cells.append(f"{d['top']}({d['share']:.0%})" if d else "-")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## D/E. Prior override rate (POR) and T6 anchoring")
    L.append("")
    L.append("| Model | T5 POR (pred ≥23) | T6 POR (pred in mean band) | T6 median prediction | GT mean |")
    L.append("|---|---|---|---|---|")
    for m in MODELS:
        d = por[m]
        L.append(f"| {m} | {d['T5_prior_rate']:.1%} | {d['T6_prior_rate']:.1%} | {d['T6_pred_median']:.0f} | {d['T6_gt_mean']:.0f} |")
    (out_dir / "deep_stats.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n-> {out_dir / 'deep_stats.md'} / deep_stats.json")


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    main()
