#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper figures (Figures 1-5, English labels, 300 dpi, PNG + PDF).

Fig1 task × model heat map (min-max normalised per task column, raw values annotated)
Fig2 T1 bias spectrum (sensitivity-specificity scatter)
Fig3 T4 confusion matrices (collapsed vs ordinal, 3 representative models)
Fig4 T3 answer collapse (top-answer share per model vs 6% in the GT)
Fig5 T6 prediction vs ground truth (3 representative models: prior anchoring vs real tracking)

Output: figures/generated/fig{1..5}_*.{png,pdf}
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
import paths
RUNS = paths.RUNS
OUT = paths.INTERMEDIATE_FIGS
OUT.mkdir(exist_ok=True)

MODELS = [
    ("qwen3-vl-flash", "Qwen3-VL-Flash"),
    ("qwen3-vl-plus", "Qwen3-VL-Plus"),
    ("glm-4.6v", "GLM-4.6V"),
    ("glm-4.5v", "GLM-4.5V"),
    ("ernie-4.5-turbo-vl", "ERNIE-4.5T-VL"),
    ("deepseek-flash", "DS-V4.1-Flash"),
    ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL"),
]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load(model):
    out = []
    for l in (RUNS / model / "records" / "OrthoBench-VG-lite-base.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:  # noqa: BLE001
                pass
    return out


D = {m: load(m) for m, _ in MODELS}


def scored(m, t, **kw):
    rs = [r for r in D[m] if r["task"] == t and r.get("score") is not None]
    for k, v in kw.items():
        rs = [r for r in rs if r.get(k) == v]
    return rs


# ---------------- Fig1: heat map ----------------
def fig1():
    tasks = [
        ("T1 Acc", lambda m: sum(r["score"]["exact"] for r in scored(m, "T1")) / max(1, len(scored(m, "T1"))), "{:.1%}"),
        ("T2 mF1@.5", lambda m: _t2f1(m), "{:.3f}"),
        ("T3 SetF1", lambda m: sum(r["score"]["f1"] for r in scored(m, "T3")) / max(1, len(scored(m, "T3"))), "{:.3f}"),
        ("T4 QWK", lambda m: _qwk(m), "{:.2f}"),
        ("T5 Cnt", lambda m: sum(r["score"]["exact"] for r in scored(m, "T5", answer_type="integer")) / max(1, len(scored(m, "T5", answer_type="integer"))), "{:.1%}"),
        ("T5 Lvl", lambda m: sum(r["score"]["exact"] for r in scored(m, "T5", answer_type="classification")) / max(1, len(scored(m, "T5", answer_type="classification"))), "{:.1%}"),
        ("T6 1/MAE", lambda m: 1 / (_mae(m)), "{:.2f}"),
    ]
    M = np.zeros((len(MODELS), len(tasks)))
    raw = [[""] * len(tasks) for _ in MODELS]
    for j, (name, fn, fmt) in enumerate(tasks):
        vals = [fn(m) for m, _ in MODELS]
        for i, v in enumerate(vals):
            raw[i][j] = fmt.format(v)
        lo, hi = min(vals), max(vals)
        M[:, j] = [(v - lo) / (hi - lo) if hi > lo else 0.5 for v in vals]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)), [t[0] for t in tasks], rotation=20, ha="right")
    ax.set_yticks(range(len(MODELS)), [d for _, d in MODELS])
    for i in range(len(MODELS)):
        for j in range(len(tasks)):
            best = M[i, j] == 1.0
            ax.text(j, i, raw[i][j], ha="center", va="center",
                    fontsize=8.5, color="white" if M[i, j] < 0.6 else "black",
                    fontweight="bold" if best else "normal")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Per-task normalized score (column best = 1.0)", fontsize=8.5)
    ax.set_title("OrthoBench-VG leaderboard: 7 models, 6 tasks / 7 metrics (non-thinking, n=4,631)", fontsize=11)
    fig.savefig(OUT / "fig1_leaderboard_heatmap.png")
    fig.savefig(OUT / "fig1_leaderboard_heatmap.pdf")
    plt.close(fig)


_cache = {}


def _t2f1(m):
    if f"t2{m}" in _cache:
        return _cache[f"t2{m}"]
    rs = scored(m, "T2")
    tp = sum(1 for r in rs for v in r["score"].get("matched_ious", []) if v >= 0.5)
    np_, ng = sum(r["score"]["n_pred"] for r in rs), sum(r["score"]["n_gt"] for r in rs)
    fp, fn = np_ - tp, ng - tp
    p = tp / (tp + fp) if tp + fp else 1.0
    q = tp / (tp + fn) if tp + fn else 1.0
    v = 2 * p * q / (p + q) if p + q else 0.0
    _cache[f"t2{m}"] = v
    return v


def _qwk(m):
    key = f"qwk{m}"
    if key in _cache:
        return _cache[key]
    import sys
    sys.path.insert(0, str(HERE))
    from stats_v3 import quadratic_weighted_kappa
    pairs = [(int(r["gt_answer"]), r["parsed_answer"]) for r in scored(m, "T4")
             if isinstance(r.get("parsed_answer"), int)]
    v = quadratic_weighted_kappa(pairs) or 0.0
    _cache[key] = v
    return v


def _mae(m):
    rs = scored(m, "T6")
    return sum(r["score"]["abs_err"] for r in rs) / max(1, len(rs))


# ---------------- Fig2: T1 bias spectrum ----------------
# manual leader-line offsets for the three clustered points at top left (points)
_LABEL_OFF = {"Qwen3-VL-Plus": (-104, -24, True), "GLM-4.6V": (-90, 10, True),
              "ERNIE-4.5T-VL": (-80, 8, True), "GLM-4.5V": (10, 9, False),
              "DS-V4.1-Flash": (-26, -20, True)}


def fig2():
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    xs, ys = [], []
    for m, d in MODELS:
        rs = scored(m, "T1")
        ab = [r for r in rs if r["score"]["gt_label"] == "abnormal"]
        no = [r for r in rs if r["score"]["gt_label"] == "normal"]
        sens = sum(1 for r in ab if r["score"]["pred_label"] == "abnormal") / len(ab)
        spec = sum(1 for r in no if r["score"]["pred_label"] == "normal") / len(no)
        xs.append(spec)
        ys.append(sens)
        dx, dy, arrow = _LABEL_OFF.get(d, (7, -3, False))
        ax.annotate(d, (spec, sens), textcoords="offset points", xytext=(dx, dy), fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="gray") if arrow else None)
    ax.scatter(xs, ys, s=60, c=range(len(MODELS)), cmap="tab10", zorder=3)
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=0.8, label="equal sens/spec")
    ax.scatter([0.5], [0.5], marker="x", c="k", s=50, zorder=3)
    ax.annotate("chance", (0.5, 0.5), textcoords="offset points", xytext=(-34, -14), fontsize=8, c="gray")
    ax.set_xlabel("Specificity (P(normal | normal))")
    ax.set_ylabel("Sensitivity (P(abnormal | abnormal))")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("T1 operating points: overcall ↔ undercall spectrum", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(OUT / "fig2_t1_bias_spectrum.png")
    fig.savefig(OUT / "fig2_t1_bias_spectrum.pdf")
    plt.close(fig)


# ---------------- Fig3: T4 confusion matrices ----------------
def fig3():
    picks = ["qwen3-vl-flash", "ernie-4.5-turbo-vl", "ling-3.0-flash-vl"]
    titles = {"qwen3-vl-flash": "Qwen3-VL-Flash (QWK 0.06,\ncollapse to grade 0)",
              "ernie-4.5-turbo-vl": "ERNIE-4.5T-VL (QWK 0.19,\ncollapse to grade 2)",
              "ling-3.0-flash-vl": "Ling-3.0-Flash-VL (QWK 0.32,\nordered errors)"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    # intersection of items scored for all three models: same test set and identical row margins (unparsed items differ by model, so they cannot be dropped per model)
    sets = [{r["id"] for r in scored(m, "T4") if isinstance(r.get("parsed_answer"), int)} for m in picks]
    common = set.intersection(*sets)
    for ax, m in zip(axes, picks):
        rs = [r for r in scored(m, "T4") if r["id"] in common and isinstance(r.get("parsed_answer"), int)]
        cm = np.zeros((5, 5), dtype=int)
        for r in rs:
            cm[int(r["gt_answer"]), r["parsed_answer"]] += 1
        im = ax.imshow(cm, cmap="Blues")
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5,
                            color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        ax.set_xticks(range(5), [f"pred {g}" for g in range(5)], fontsize=7.5, rotation=45)
        ax.set_yticks(range(5), [f"true {g}" for g in range(5)], fontsize=7.5)
        ax.set_title(f"{chr(97 + list(picks).index(m))}) " + titles[m], fontsize=9)
        ax.spines[:].set_visible(False)
    fig.suptitle(f"T4 KL-grade confusion matrices: collapse vs. ordered reading (common n={len(common)}, KL 0-4)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_t4_confusion.png")
    fig.savefig(OUT / "fig3_t4_confusion.pdf")
    plt.close(fig)


# ---------------- Fig4: T3 collapse ----------------
def fig4():
    shares, uniqs, names = [], [], []
    for m, d in MODELS:
        rs = [r for r in D[m] if r["task"] == "T3" and r.get("parsed_answer") is not None]
        c = Counter(tuple(r["parsed_answer"]) for r in rs)
        shares.append(100 * c.most_common(1)[0][1] / len(rs))
        uniqs.append(len(c))
        names.append(d)
    order = np.argsort(shares)
    shares = [shares[i] for i in order]
    names = [names[i] for i in order]
    uniqs = [uniqs[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    bars = ax.barh(names, shares, color="#4c72b0")
    for b, u, s in zip(bars, uniqs, shares):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{s:.0f}% (uniq={u})",
                va="center", fontsize=8.5)
    ax.axvline(6, ls="--", c="crimson", lw=1.2, label="GT majority combo (6%)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_xlabel("Share of the single most frequent answer (%) over 750 distinct fractures")
    ax.set_xlim(0, 118)
    ax.set_title("T3 AO-classification: answer collapse (no per-image classification)", fontsize=11)
    fig.savefig(OUT / "fig4_t3_collapse.png")
    fig.savefig(OUT / "fig4_t3_collapse.pdf")
    plt.close(fig)


# ---------------- Fig5: T6 scatter ----------------
def fig5():
    picks = ["ling-3.0-flash-vl", "glm-4.6v", "qwen3-vl-flash"]
    titles = {"ling-3.0-flash-vl": "Ling-3.0-Flash-VL (MAE 33.1)",
              "glm-4.6v": "GLM-4.6V (MAE 50.3, anchored at 144mo)",
              "qwen3-vl-flash": "Qwen3-VL-Flash (MAE 42.7)"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True, sharex=True)
    for ax, m in zip(axes, picks):
        rs = scored(m, "T6")
        g = np.array([float(r["gt_answer"]) for r in rs])
        p = np.array([float(r["parsed_answer"]) for r in rs])
        ax.scatter(g, p, s=6, alpha=0.35, c="#4c72b0", edgecolors="none")
        lim = [0, 240]
        ax.plot(lim, lim, ls="--", c="gray", lw=0.9)
        mu = g.mean()
        ax.axhline(mu, c="crimson", lw=1.0, ls=":")
        ax.text(4, mu + 5, f"GT mean {mu:.0f}mo", c="crimson", fontsize=7.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Ground-truth bone age (months)")
        ax.set_title(f"{chr(97 + picks.index(m))}) " + titles[m], fontsize=9)
    axes[0].set_ylabel("Predicted bone age (months)")
    fig.suptitle("T6 bone-age regression: prior anchoring vs. true tracking", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_t6_scatter.png")
    fig.savefig(OUT / "fig5_t6_scatter.pdf")
    plt.close(fig)


# ---------------- Fig7 (draft): benchmark construction and evaluation pipeline (code-drawn overview) ----------------
def fig7():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(x, y, w, h, head, body, fc="#eef2f8", ec="#4c72b0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h - 0.30, head, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#22344d")
        ax.text(x + w / 2, y + (h - 0.30) / 2 - 0.06, body, ha="center", va="center",
                fontsize=7.6, color="#333", linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.3, color="#667788"))

    W, H, Y1, Y2 = 3.05, 1.72, 2.62, 0.34
    G = 0.42
    X = [0.28, 0.28 + W + G, 0.28 + 2 * (W + G)]
    # top row (left → right): 1 sources → 2 unified format → 3 homogeneity audit
    box(X[0], Y1, W, H, "1 · Five public datasets",
        "MURA · GRAZPEDWRI-DX\nOAI · VerSe · RSNA bone age\nsix tasks T1–T6")
    box(X[1], Y1, W, H, "2 · Unified open-ended format",
        "one question per image\nno multiple choice\n9,500 items", fc="#f4f7fb")
    box(X[2], Y1, W, H, "3 · Homogeneity audit",
        "image (MD5) · patient · examination\n8,497 items · 8,083 unique images\n−1,003 records (10.6%)",
        fc="#fdf6ec", ec="#c99a4b")
    # bottom row (right → left): 4 lite sampling → 5 evaluation → 6 scoring and behaviour analysis
    box(X[2], Y2, W, H, "4 · Deterministic stratified sample",
        "OrthoBench-VG-lite\n4,631 items · 4,217 images\nsystematic by item ID (no RNG)",
        fc="#fdf6ec", ec="#c99a4b")
    box(X[1], Y2, W, H, "5 · Evaluation",
        "7 general VLMs · 6 vendors\nofficial APIs · non-thinking · temp 0\n17–19 Sep 2026 · 32,417 calls",
        fc="#eef7f0", ec="#5b8a6e")
    box(X[0], Y2, W, H, "6 · Scoring & behavioural analyses",
        "single parser v3.2\ncollapse · prior-override · MCQ probe\nperturbation arms · K = 3 repeats",
        fc="#eef7f0", ec="#5b8a6e")
    # arrows: 1→2→3 (top row, rightwards), 3→4 (down on the right), 4→5→6 (bottom row, leftwards)
    for (xa, xb) in ((0, 1), (1, 2)):
        arrow(X[xa] + W + 0.03, Y1 + H / 2, X[xb] - 0.03 - 0.10, Y1 + H / 2)
    arrow(X[2] + W / 2, Y1 - 0.03, X[2] + W / 2, Y2 + H + 0.03)
    for (xa, xb) in ((2, 1), (1, 0)):
        arrow(X[xa] - 0.03, Y2 + H / 2, X[xb] + W + 0.03 + 0.10, Y2 + H / 2)
    ax.set_title("OrthoBench-VG: construction and evaluation pipeline", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_benchmark_overview.png", dpi=200)
    fig.savefig(OUT / "fig7_benchmark_overview.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig7()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:36s} {f.stat().st_size/1024:.0f} KB")
