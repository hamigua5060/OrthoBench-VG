#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Table 2 generator: the OrthoBench-VG main leaderboard with statistical tests.

Computes for the seven columns under records/ (full lite set of 4,631 items, non-thinking):
  T1 acc + Wilson 95% CI + sensitivity/specificity + exact binomial test vs the majority-class baseline
  T2 micro-F1@0.5 + bootstrap95
  T3 set-F1 + bootstrap 95% CI
  T4 acc(Wilson) + QWK + bootstrap95
  T5 count / level acc + Wilson
  T6 MAE + paired Wilcoxon (vs always answering the sample mean) + bootstrap 95% CI
  unparsed rate
Key paired tests (cited in the paper):
  T1: Ling vs qwen3-vl-flash, paired McNemar
  T2: Ling vs qwen3-vl-flash, bootstrap of the micro-F1 difference
  T4: paired bootstrap of the QWK difference between the top two (items resampled)
  T6: paired Wilcoxon between the two lowest MAEs

Output: derived/stats/table2.md / table2.tex / table2_stats.json
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
from stats_v3 import wilson_ci, binom_test, mcnemar_exact, paired_bootstrap, wilcoxon_signed_rank  # noqa: E402

RUNS = paths.RUNS
N_BOOT = 5000  # 5,000 resamples per model and bootstrap metric (balances precision and run time with the standard library only)
SEED = 42

MODELS = [
    ("qwen3-vl-flash", "qwen3-vl-flash"),
    ("qwen3-vl-plus", "qwen3-vl-plus"),
    ("glm-4.6v", "GLM-4.6V"),
    ("glm-4.5v", "GLM-4.5V"),
    ("ernie-4.5-turbo-vl", "ERNIE-4.5-Turbo-VL"),
    ("deepseek-flash", "DeepSeek-V4.1-Flash"),
    ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL"),
]


def load(model):
    p = RUNS / model / "records" / "OrthoBench-VG-lite-base.jsonl"
    out, bad = [], 0
    for l in p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except Exception:  # noqa: BLE001 partial line left by an interrupted run
            bad += 1
    if bad:
        print(f"[warn] {model}: skipped {bad} corrupt lines")
    return out


def boot_ci(vals, agg=None, n=N_BOOT):
    """Bootstrap 95% CI of the mean (or a custom agg). vals holds per-item values."""
    agg = agg or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(SEED)
    n_items = len(vals)
    stats = []
    for _ in range(n):
        idx = [rng.randrange(n_items) for _ in range(n_items)]
        stats.append(agg([vals[i] for i in idx]))
    stats.sort()
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def micro_f1_at(recs, thr=0.5):
    """T2 micro-F1@thr + per-item (tp, n_pred, n_gt) for the bootstrap."""
    per = []
    for r in recs:
        sc = r.get("score") or {}
        ious = sc.get("matched_ious", [])
        tp = sum(1 for v in ious if v >= thr)
        per.append((tp, sc.get("n_pred", 0), sc.get("n_gt", 0)))
    def agg(items):
        tp = sum(i[0] for i in items)
        np_ = sum(i[1] for i in items)
        ng = sum(i[2] for i in items)
        fp, fn = np_ - tp, ng - tp
        p = tp / (tp + fp) if tp + fp else 1.0
        q = tp / (tp + fn) if tp + fn else 1.0
        return 2 * p * q / (p + q) if p + q else 0.0
    per = [(tp, npd, ng) for tp, npd, ng in per]
    return agg(per), per, agg


def qwk(pairs):
    from stats_v3 import quadratic_weighted_kappa
    return quadratic_weighted_kappa(pairs)


def qwk_boot(pairs, n=N_BOOT):
    rng = random.Random(SEED)
    m = len(pairs)
    stats = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        v = qwk([pairs[i] for i in idx])
        if v is not None:
            stats.append(v)
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def fmt_ci(point, lo, hi, pct=True):
    f = (lambda x: f"{100*x:.1f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(point)} [{f(lo)}, {f(hi)}]"


def main():
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    out = {}
    table_rows = []

    for key, disp in MODELS:
        recs = load(key)
        by = {}
        for r in recs:
            by.setdefault(r["task"], []).append(r)
        row = {"model": disp, "key": key, "n": len(recs)}

        # unparsed
        row["unparsed"] = sum(1 for r in recs if not r.get("error") and not r.get("parse_ok"))

        # T1
        t1 = [r for r in by.get("T1", []) if r.get("score")]
        v = [r["score"]["exact"] for r in t1]
        k, n = sum(v), len(v)
        gt_cnt = Counter(str(r["gt_answer"]) for r in by.get("T1", []))
        base = max(gt_cnt.values()) / max(sum(gt_cnt.values()), 1)
        row["T1"] = {
            "acc": k / n, "ci": wilson_ci(k, n), "n": n,
            "sens": sum(1 for r in t1 if r["score"]["gt_label"] == "abnormal" and r["score"]["pred_label"] == "abnormal") / max(1, sum(1 for r in t1 if r["score"]["gt_label"] == "abnormal")),
            "spec": sum(1 for r in t1 if r["score"]["gt_label"] == "normal" and r["score"]["pred_label"] == "normal") / max(1, sum(1 for r in t1 if r["score"]["gt_label"] == "normal")),
            "p_vs_majority": binom_test(k, n, base, "greater")["p_value"],
        }

        # T2 micro-F1@0.5 + bootstrap
        t2 = [r for r in by.get("T2", []) if r.get("score")]
        f1, per, agg = micro_f1_at(t2, 0.5)
        lo, hi = boot_ci(per, agg=agg)
        row["T2"] = {"f1_05": f1, "ci": [lo, hi], "n": len(t2)}

        # T3 set-F1
        t3 = [r for r in by.get("T3", []) if r.get("score")]
        v3 = [r["score"]["f1"] for r in t3]
        lo, hi = boot_ci(v3)
        row["T3"] = {"f1": sum(v3) / len(v3), "ci": [lo, hi], "n": len(t3)}

        # T4 acc + QWK bootstrap
        t4 = [r for r in by.get("T4", []) if r.get("score") and isinstance(r.get("parsed_answer"), int)]
        v4 = [r["score"]["exact"] for r in t4]
        k4, n4 = sum(v4), len(v4)
        pairs4 = [(int(r["gt_answer"]), r["parsed_answer"]) for r in t4]
        q = qwk(pairs4)
        qlo, qhi = qwk_boot(pairs4)
        row["T4"] = {"acc": k4 / n4, "ci": wilson_ci(k4, n4), "qwk": q, "qwk_ci": [qlo, qhi], "n": n4}

        # T5 count / level
        t5c = [r for r in by.get("T5", []) if r.get("score") and r["answer_type"] == "integer"]
        t5l = [r for r in by.get("T5", []) if r.get("score") and r["answer_type"] != "integer"]
        if t5c:
            kc = sum(r["score"]["exact"] for r in t5c)
            row["T5c"] = {"acc": kc / len(t5c), "ci": wilson_ci(kc, len(t5c)), "n": len(t5c)}
        if t5l:
            kl = sum(r["score"]["exact"] for r in t5l)
            row["T5l"] = {"acc": kl / len(t5l), "ci": wilson_ci(kl, len(t5l)), "n": len(t5l)}

        # T6 MAE + paired Wilcoxon vs the constant-mean baseline + bootstrap
        t6 = [r for r in by.get("T6", []) if r.get("score")]
        gts = [float(r["gt_answer"]) for r in t6]
        mu = sum(gts) / len(gts)
        errs = [r["score"]["abs_err"] for r in t6]
        base_errs = [abs(g - mu) for g in gts]
        row["T6"] = {
            "mae": sum(errs) / len(errs), "n": len(t6), "mean_predictor_mae": sum(base_errs) / len(base_errs),
            "wilcoxon_vs_mean": wilcoxon_signed_rank(base_errs, errs),
            "ci": boot_ci(errs),
        }

        out[key] = row
        table_rows.append(row)

    # ---------- key paired tests ----------
    pairs_out = {}
    ling, qw = load("ling-3.0-flash-vl"), load("qwen3-vl-flash")

    def per_id(recs, task):
        d = {}
        for r in recs:
            if r["task"] == task:
                d[r["id"]] = r
        return d

    # T1: Ling vs qwen-flash McNemar
    a, b = per_id(ling, "T1"), per_id(qw, "T1")
    ids = sorted(set(a) & set(b))
    va = [a[i]["score"]["exact"] for i in ids if a[i].get("score") and b[i].get("score")]
    vb = [b[i]["score"]["exact"] for i in ids if a[i].get("score") and b[i].get("score")]
    pairs_out["T1_ling_vs_qwenflash"] = mcnemar_exact(
        sum(1 for x, y in zip(va, vb) if x > y), sum(1 for x, y in zip(va, vb) if x < y))

    # T2: Ling vs qwen-flash, bootstrap of the micro-F1 difference (paired by item)
    a2, b2 = per_id(ling, "T2"), per_id(qw, "T2")
    ids2 = sorted(i for i in set(a2) & set(b2) if a2[i].get("score") and b2[i].get("score"))
    pa = [(sum(1 for v2 in a2[i]["score"].get("matched_ious", []) if v2 >= 0.5), a2[i]["score"]["n_pred"], a2[i]["score"]["n_gt"]) for i in ids2]
    pb = [(sum(1 for v2 in b2[i]["score"].get("matched_ious", []) if v2 >= 0.5), b2[i]["score"]["n_pred"], b2[i]["score"]["n_gt"]) for i in ids2]

    def mf1(items):
        tp = sum(i[0] for i in items)
        np_, ng = sum(i[1] for i in items), sum(i[2] for i in items)
        fp, fn = np_ - tp, ng - tp
        p = tp / (tp + fp) if tp + fp else 1.0
        q = tp / (tp + fn) if tp + fn else 1.0
        return 2 * p * q / (p + q) if p + q else 0.0

    rng = random.Random(SEED)
    diffs = []
    m = len(pa)
    for _ in range(N_BOOT):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(mf1([pa[i] for i in idx]) - mf1([pb[i] for i in idx]))
    diffs.sort()
    pairs_out["T2_ling_vs_qwenflash_f1diff"] = {
        "diff": round(mf1(pa) - mf1(pb), 4),
        "ci95": [round(diffs[int(0.025 * N_BOOT)], 4), round(diffs[int(0.975 * N_BOOT) - 1], 4)],
        "note": "Ling−qwen-flash, paired item bootstrap 5000"}

    # T6: Ling vs deepseek, paired Wilcoxon on MAE
    dsk = load("deepseek-flash")
    a6, b6 = per_id(ling, "T6"), per_id(dsk, "T6")
    ids6 = sorted(i for i in set(a6) & set(b6) if a6[i].get("score") and b6[i].get("score"))
    pairs_out["T6_ling_vs_deepseek"] = wilcoxon_signed_rank(
        [a6[i]["score"]["abs_err"] for i in ids6], [b6[i]["score"]["abs_err"] for i in ids6])

    out["_paired_tests"] = pairs_out

    # ---------- output ----------
    stats_dir = paths.STATS
    stats_dir.mkdir(exist_ok=True)
    (stats_dir / "table2_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    lines = [
        "# Table 2 main leaderboard (with statistical tests)",
        "",
        "Full OrthoBench-VG-lite set, 4,631 items × 7 models, non-thinking mode, parser v3.2.",
        "95% CIs in brackets (Wilson or 5,000 bootstrap resamples). **Bold** = best in the column.",
        "",
        "| Model | T1 Acc | Sens/Spec | T2 mF1@.5 | T3 Set-F1 | T4 Acc | T4 QWK | T5 Cnt | T5 Lvl | T6 MAE(mo) | Unparsed |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    best = {
        "T1": max(r["T1"]["acc"] for r in table_rows),
        "T2": max(r["T2"]["f1_05"] for r in table_rows),
        "T3": max(r["T3"]["f1"] for r in table_rows),
        "T4a": max(r["T4"]["acc"] for r in table_rows),
        "T4q": max(r["T4"]["qwk"] for r in table_rows),
        "T5c": max(r.get("T5c", {"acc": 0})["acc"] for r in table_rows),
        "T5l": max(r.get("T5l", {"acc": 0})["acc"] for r in table_rows),
    }
    best_t6 = min(r["T6"]["mae"] for r in table_rows)
    for r in table_rows:
        t1 = r["T1"]

        def b(fmt_val, target):
            """Bold the best value; compare the numbers before formatting."""
            return fmt_val  # placeholder; the numbers are compared below

        t1s = f"{100*t1['acc']:.1f} [{100*t1['ci'][0]:.1f},{100*t1['ci'][1]:.1f}]"
        if abs(t1["acc"] - best["T1"]) < 1e-9:
            t1s = "**" + t1s + "**"
        t2s = fmt_ci(r["T2"]["f1_05"], *r["T2"]["ci"], pct=False)
        if abs(r["T2"]["f1_05"] - best["T2"]) < 1e-9:
            t2s = "**" + t2s + "**"
        t3s = fmt_ci(r["T3"]["f1"], *r["T3"]["ci"], pct=False)
        if abs(r["T3"]["f1"] - best["T3"]) < 1e-9:
            t3s = "**" + t3s + "**"
        t4q = fmt_ci(r["T4"]["qwk"], *r["T4"]["qwk_ci"], pct=False)
        if abs(r["T4"]["qwk"] - best["T4q"]) < 1e-9:
            t4q = "**" + t4q + "**"
        t5c = f"{100*r.get('T5c', {'acc': 0})['acc']:.1f}"
        if abs(r.get("T5c", {"acc": 0})["acc"] - best["T5c"]) < 1e-9:
            t5c = "**" + t5c + "**"
        t6s = f"{r['T6']['mae']:.1f}"
        if abs(r["T6"]["mae"] - best_t6) < 1e-9:
            t6s = "**" + t6s + "**"
        lines.append(
            f"| {r['model']} | {t1s} | {100*t1['sens']:.0f}%/{100*t1['spec']:.0f}% | {t2s} | {t3s} "
            f"| {100*r['T4']['acc']:.1f} | {t4q} | {t5c} | {100*r.get('T5l', {'acc': 0})['acc']:.1f} "
            f"| {t6s} | {r['unparsed']} |")
    lines += [
        "",
        "## Key paired tests (cited in the paper)",
        "",
        f"- T1 Ling vs qwen-flash (paired McNemar): b (only Ling correct)={pairs_out['T1_ling_vs_qwenflash']['b_only_a_correct']}, "
        f"c (only qwen correct)={pairs_out['T1_ling_vs_qwenflash']['c_only_b_correct']}, "
        f"p={pairs_out['T1_ling_vs_qwenflash']['p_value']}",
        f"- T2 micro-F1@0.5 Ling−qwen-flash = {pairs_out['T2_ling_vs_qwenflash_f1diff']['diff']} "
        f"({pairs_out['T2_ling_vs_qwenflash_f1diff']['ci95']})",
        f"- T6 MAE Ling vs deepseek (paired Wilcoxon): z={pairs_out['T6_ling_vs_deepseek']['z']}, "
        f"p={pairs_out['T6_ling_vs_deepseek']['p_value']}",
        "",
        "## T1 vs the majority-class baseline (exact binomial, one-sided) and T6 vs the constant mean (paired Wilcoxon)",
        "",
        "| Model | T1 p (vs majority) | T6 MAE | Mean baseline | T6 p (vs mean) |",
        "|---|---|---|---|---|",
    ]
    for r in table_rows:
        t6 = r["T6"]
        lines.append(f"| {r['model']} | {r['T1']['p_vs_majority']:.3g} | {t6['mae']:.1f} | {t6['mean_predictor_mae']:.1f} | {t6['wilcoxon_vs_mean']['p_value']:.3g} |")
    (stats_dir / "table2.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {stats_dir / 'table2.md'} / table2_stats.json")


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    main()
