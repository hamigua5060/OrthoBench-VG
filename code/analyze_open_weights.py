#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge the four open-weight columns into the main leaderboard: statistics for all 11 columns under one definition.

Reuses the metric definitions of make_table2.py (parser v3.2, full lite set of 4,631 items, non-thinking):
  T1 acc (Wilson) + sensitivity/specificity + exact binomial test vs the majority class
  T2 micro-F1@0.5 + bootstrap
  T3 set-F1 + bootstrap
  T4 acc(Wilson) + QWK + bootstrap
  T5 count / level acc (Wilson)
  T6 MAE + paired Wilcoxon (vs mean-predictor baseline) + bootstrap
Output: derived/stats/stats_open_weights.json / .md
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
from stats_v3 import (  # noqa: E402
    wilson_ci, binom_test, quadratic_weighted_kappa, wilcoxon_signed_rank,
)

RUNS = paths.RUNS
NEW_RUNS = paths.NEW_RUNS
N_BOOT = 2000
SEED = 42

# (key, display name, data root, category)
MODELS = [
    ("qwen3-vl-flash", "qwen3-vl-flash", RUNS, "API"),
    ("qwen3-vl-plus", "qwen3-vl-plus", RUNS, "API"),
    ("glm-4.6v", "GLM-4.6V", RUNS, "API"),
    ("glm-4.5v", "GLM-4.5V", RUNS, "API"),
    ("ernie-4.5-turbo-vl", "ERNIE-4.5-Turbo-VL", RUNS, "API"),
    ("deepseek-flash", "DeepSeek-V4.1-Flash", RUNS, "API"),
    ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL", RUNS, "API"),
    ("gemma-4-e4b", "Gemma-4-E4B", NEW_RUNS, "Open"),
    ("gemma-4-e2b", "Gemma-4-E2B", NEW_RUNS, "Open"),
    ("medgemma-1.5-4b", "MedGemma-1.5-4B", NEW_RUNS, "Open"),
    ("lfm2.5-vl-3b", "LFM2.5-VL-3B", NEW_RUNS, "Open"),
]


def load(root: Path, key: str):
    p = root / key / "records" / "OrthoBench-VG-lite-base.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def boot_ci(vals, agg=None, n=N_BOOT):
    agg = agg or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(SEED)
    m = len(vals)
    st = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        st.append(agg([vals[i] for i in idx]))
    st.sort()
    return st[int(0.025 * n)], st[int(0.975 * n) - 1]


def micro_f1_agg(items):
    tp = sum(i[0] for i in items)
    npred = sum(i[1] for i in items)
    ngt = sum(i[2] for i in items)
    fp, fn = npred - tp, ngt - tp
    p = tp / (tp + fp) if tp + fp else 1.0
    q = tp / (tp + fn) if tp + fn else 1.0
    return 2 * p * q / (p + q) if p + q else 0.0


def qwk(pairs):
    return quadratic_weighted_kappa(pairs)


def qwk_boot(pairs, n=N_BOOT):
    rng = random.Random(SEED)
    m = len(pairs)
    st = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        v = qwk([pairs[i] for i in idx])
        if v is not None:
            st.append(v)
    st.sort()
    return st[int(0.025 * len(st))], st[int(0.975 * len(st)) - 1]


def compute(key, disp, root, kind):
    recs = load(root, key)
    by = {}
    for r in recs:
        by.setdefault(r["task"], []).append(r)
    row = {"model": disp, "key": key, "kind": kind, "n": len(recs)}
    row["unparsed"] = sum(1 for r in recs if not r.get("error") and not r.get("parse_ok"))

    t1 = [r for r in by.get("T1", []) if r.get("score")]
    v = [r["score"]["exact"] for r in t1]
    k, n = sum(v), len(v)
    gt_cnt = Counter(str(r["gt_answer"]) for r in by.get("T1", []))
    base = max(gt_cnt.values()) / max(sum(gt_cnt.values()), 1)
    ab = [r for r in t1 if r["score"].get("gt_label") == "abnormal"]
    no = [r for r in t1 if r["score"].get("gt_label") == "normal"]
    row["T1"] = {
        "acc": k / n, "ci": wilson_ci(k, n), "n": n, "majority": base,
        "sens": sum(1 for r in ab if r["score"]["pred_label"] == "abnormal") / max(1, len(ab)),
        "spec": sum(1 for r in no if r["score"]["pred_label"] == "normal") / max(1, len(no)),
        "p_vs_majority": binom_test(k, n, base, "greater")["p_value"],
    }

    t2 = [r for r in by.get("T2", []) if r.get("score")]
    per = []
    for r in t2:
        sc = r["score"]
        tp = sum(1 for x in sc.get("matched_ious", []) if x >= 0.5)
        per.append((tp, sc.get("n_pred", 0), sc.get("n_gt", 0)))
    lo, hi = boot_ci(per, agg=micro_f1_agg)
    row["T2"] = {"f1_05": micro_f1_agg(per), "ci": [lo, hi], "n": len(t2)}

    t3 = [r for r in by.get("T3", []) if r.get("score")]
    v3 = [r["score"]["f1"] for r in t3]
    lo, hi = boot_ci(v3)
    row["T3"] = {"f1": sum(v3) / len(v3), "ci": [lo, hi], "n": len(t3)}

    t4 = [r for r in by.get("T4", []) if r.get("score") and isinstance(r.get("parsed_answer"), int)]
    v4 = [r["score"]["exact"] for r in t4]
    k4, n4 = sum(v4), len(v4)
    pairs4 = [(int(r["gt_answer"]), r["parsed_answer"]) for r in t4]
    q = qwk(pairs4)
    qlo, qhi = qwk_boot(pairs4)
    row["T4"] = {
        "acc": k4 / n4, "ci": wilson_ci(k4, n4), "qwk": q,
        "qwk_ci": [qlo, qhi], "n": n4,
    }

    t5c = [r for r in by.get("T5", []) if r.get("score") and r["answer_type"] == "integer"]
    t5l = [r for r in by.get("T5", []) if r.get("score") and r["answer_type"] != "integer"]
    if t5c:
        kc = sum(r["score"]["exact"] for r in t5c)
        row["T5c"] = {"acc": kc / len(t5c), "ci": wilson_ci(kc, len(t5c)), "n": len(t5c)}
    if t5l:
        kl = sum(r["score"]["exact"] for r in t5l)
        row["T5l"] = {"acc": kl / len(t5l), "ci": wilson_ci(kl, len(t5l)), "n": len(t5l)}

    t6 = [r for r in by.get("T6", []) if r.get("score")]
    gts = [float(r["gt_answer"]) for r in t6]
    mu = sum(gts) / len(gts)
    errs = [r["score"]["abs_err"] for r in t6]
    base_errs = [abs(g - mu) for g in gts]
    lo, hi = boot_ci(errs)
    med = sorted(float(r["parsed_answer"]) for r in t6
                 if isinstance(r.get("parsed_answer"), (int, float)))
    row["T6"] = {
        "mae": sum(errs) / len(errs), "ci": [lo, hi], "n": len(t6),
        "mean_predictor_mae": sum(base_errs) / len(base_errs),
        "win_rate_vs_mean": sum(1 for a, b in zip(errs, base_errs) if a < b) / len(errs),
        "wilcoxon_vs_mean": wilcoxon_signed_rank(base_errs, errs),
        "pred_median": med[len(med) // 2] if med else None,
    }
    return row


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    rows = [compute(*m) for m in MODELS]

    out = paths.STATS / "stats_open_weights.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def f(x, p=1):
        return f"{100*x:.{p}f}" if x is not None else "-"

    lines = []
    lines.append("| Model | Type | T1 acc | Sens/Spec | T2 F1@.5 | T3 set-F1 | T4 acc | T4 QWK | T5 count | T5 level | T6 MAE | Unparsed |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        t1, t2, t3, t4 = r["T1"], r["T2"], r["T3"], r["T4"]
        t5c = r.get("T5c", {}).get("acc")
        t5l = r.get("T5l", {}).get("acc")
        lines.append(
            f"| {r['model']} | {r['kind']} | {f(t1['acc'])} [{f(t1['ci'][0])}, {f(t1['ci'][1])}] "
            f"| {f(t1['sens'],0)}/{f(t1['spec'],0)} "
            f"| {t2['f1_05']:.3f} [{t2['ci'][0]:.3f}, {t2['ci'][1]:.3f}] "
            f"| {t3['f1']:.3f} [{t3['ci'][0]:.3f}, {t3['ci'][1]:.3f}] "
            f"| {f(t4['acc'])} | {t4['qwk']:.3f} [{t4['qwk_ci'][0]:.3f}, {t4['qwk_ci'][1]:.3f}] "
            f"| {f(t5c) if t5c is not None else '-'} | {f(t5l) if t5l is not None else '-'} "
            f"| {r['T6']['mae']:.1f} | {r['unparsed']} |"
        )
    md = "\n".join(lines)
    (paths.STATS / "stats_open_weights.md").write_text(
        "# Statistics for all 11 columns (one definition)\n\n" + md + "\n", encoding="utf-8")

    print(md)
    print()
    print("T6 mean-predictor baseline MAE =", round(rows[0]["T6"]["mean_predictor_mae"], 1))
    print()
    print("| Model | T6 median prediction | Share better than mean predictor | Wilcoxon p |")
    print("|---|---|---|---|")
    for r in rows:
        t6 = r["T6"]
        print(f"| {r['model']} | {t6['pred_median']} | {f(t6['win_rate_vs_mean'])}% "
              f"| {t6['wilcoxon_vs_mean'].get('p_value', float('nan')):.3g} |")


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    main()
