#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""11-column figures: Fig1 heat map / Fig2 T1 operating points / Fig4 T3 collapse / Fig5 T6 scatter.

Same style as make_figures.py, but with the four self-hosted open-weight columns,
and Fig2/Fig4 use different markers for API and open-weight columns.
Output goes to figures/generated-openw/; the journal versions are made by make_figures_npj.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
from stats_v3 import quadratic_weighted_kappa  # noqa: E402

RUNS = paths.RUNS
NEW_RUNS = paths.NEW_RUNS
OUT = paths.FIGURES / "generated-openw"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# (records directory, legend name, data root, type)
MODELS = [
    ("qwen3-vl-flash", "Qwen3-VL-Flash", RUNS, "api"),
    ("qwen3-vl-plus", "Qwen3-VL-Plus", RUNS, "api"),
    ("glm-4.6v", "GLM-4.6V", RUNS, "api"),
    ("glm-4.5v", "GLM-4.5V", RUNS, "api"),
    ("ernie-4.5-turbo-vl", "ERNIE-4.5T-VL", RUNS, "api"),
    ("deepseek-flash", "DS-V4.1-Flash", RUNS, "api"),
    ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL", RUNS, "api"),
    ("gemma-4-e4b", "Gemma-4-E4B", NEW_RUNS, "open"),
    ("gemma-4-e2b", "Gemma-4-E2B", NEW_RUNS, "open"),
    ("medgemma-1.5-4b", "MedGemma-1.5-4B", NEW_RUNS, "open"),
    ("lfm2.5-vl-3b", "LFM2.5-VL-3B", NEW_RUNS, "open"),
]

C_API = "#4c72b0"
C_OPEN = "#dd8452"


def load(root, model):
    out = []
    p = root / model / "records" / "OrthoBench-VG-lite-base.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                pass
    return out


D = {m: load(r, m) for m, _, r, _ in MODELS}


def scored(m, t, **kw):
    rs = [r for r in D[m] if r["task"] == t and r.get("score") is not None]
    for k, v in kw.items():
        rs = [r for r in rs if r.get(k) == v]
    return rs


def _t2f1(m):
    rs = scored(m, "T2")
    tp = sum(1 for r in rs for v in r["score"].get("matched_ious", []) if v >= 0.5)
    np_ = sum(r["score"]["n_pred"] for r in rs)
    ng = sum(r["score"]["n_gt"] for r in rs)
    fp, fn = np_ - tp, ng - tp
    p = tp / (tp + fp) if tp + fp else 1.0
    q = tp / (tp + fn) if tp + fn else 1.0
    return 2 * p * q / (p + q) if p + q else 0.0


def _qwk(m):
    pairs = [(int(r["gt_answer"]), r["parsed_answer"]) for r in scored(m, "T4")
             if isinstance(r.get("parsed_answer"), int)]
    return quadratic_weighted_kappa(pairs) or 0.0


def _mae(m):
    rs = scored(m, "T6")
    return sum(r["score"]["abs_err"] for r in rs) / max(1, len(rs))


# ---------------- Fig1 ----------------
def fig1():
    tasks = [
        ("T1 Acc", lambda m: sum(r["score"]["exact"] for r in scored(m, "T1")) / max(1, len(scored(m, "T1"))), "{:.1%}"),
        ("T2 mF1@.5", _t2f1, "{:.3f}"),
        ("T3 SetF1", lambda m: sum(r["score"]["f1"] for r in scored(m, "T3")) / max(1, len(scored(m, "T3"))), "{:.3f}"),
        ("T4 QWK", _qwk, "{:.2f}"),
        ("T5 Cnt", lambda m: sum(r["score"]["exact"] for r in scored(m, "T5", answer_type="integer")) / max(1, len(scored(m, "T5", answer_type="integer"))), "{:.1%}"),
        ("T5 Lvl", lambda m: sum(r["score"]["exact"] for r in scored(m, "T5", answer_type="classification")) / max(1, len(scored(m, "T5", answer_type="classification"))), "{:.1%}"),
        ("T6 1/MAE", lambda m: 1 / _mae(m), "{:.2f}"),
    ]
    M = np.zeros((len(MODELS), len(tasks)))
    raw = [[""] * len(tasks) for _ in MODELS]
    for j, (_, fn, fmt) in enumerate(tasks):
        vals = [fn(m) for m, _, _, _ in MODELS]
        for i, v in enumerate(vals):
            raw[i][j] = fmt.format(v)
        lo, hi = min(vals), max(vals)
        M[:, j] = [(v - lo) / (hi - lo) if hi > lo else 0.5 for v in vals]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)), [t[0] for t in tasks], rotation=20, ha="right")
    labels = [d + ("" if k == "api" else " †") for _, d, _, k in MODELS]
    ax.set_yticks(range(len(MODELS)), labels)
    for i in range(len(MODELS)):
        for j in range(len(tasks)):
            best = M[i, j] == 1.0
            ax.text(j, i, raw[i][j], ha="center", va="center",
                    fontsize=8.5, color="white" if M[i, j] < 0.6 else "black",
                    fontweight="bold" if best else "normal")
    # divider between API and open-weight columns
    n_api = sum(1 for *_, k in MODELS if k == "api")
    ax.axhline(n_api - 0.5, color="white", lw=2.2)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Per-task normalized score (column best = 1.0)", fontsize=8.5)
    ax.set_title("OrthoBench-VG leaderboard: 11 models, 6 tasks / 7 metrics (non-thinking, n=4,631)\n"
                 "† open-weight, self-hosted (bf16, single RTX 4090)", fontsize=10.5)
    fig.savefig(OUT / "fig1_leaderboard_heatmap.png")
    plt.close(fig)


# ---------------- Fig2 ----------------
# (dx, dy, draw leader line, horizontal alignment)
_OFF = {
    "GLM-4.6V": (-14, 30, True, "right"),
    "Qwen3-VL-Plus": (-14, 2, True, "right"),
    "ERNIE-4.5T-VL": (-14, -26, True, "right"),
    "DS-V4.1-Flash": (-14, -32, True, "right"),
    "GLM-4.5V": (10, 14, False, "left"),
    "Qwen3-VL-Flash": (10, 10, False, "left"),
    "LFM2.5-VL-3B": (-12, -30, True, "right"),
    "Gemma-4-E4B": (10, -26, True, "left"),
    "Ling-3.0-Flash-VL": (10, 2, False, "left"),
    "Gemma-4-E2B": (10, -8, False, "left"),
    "MedGemma-1.5-4B": (-14, 0, True, "right"),
}


def fig2():
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for m, d, _, kind in MODELS:
        rs = scored(m, "T1")
        ab = [r for r in rs if r["score"]["gt_label"] == "abnormal"]
        no = [r for r in rs if r["score"]["gt_label"] == "normal"]
        sens = sum(1 for r in ab if r["score"]["pred_label"] == "abnormal") / len(ab)
        spec = sum(1 for r in no if r["score"]["pred_label"] == "normal") / len(no)
        dx, dy, arrow, ha = _OFF.get(d, (7, -3, False, "left"))
        ax.scatter([spec], [sens], s=70 if kind == "api" else 85,
                   marker="o" if kind == "api" else "s",
                   c=C_API if kind == "api" else C_OPEN,
                   edgecolors="white", linewidths=0.8, zorder=3)
        ax.annotate(d, (spec, sens), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.2, ha=ha,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="gray") if arrow else None)
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=0.8)
    ax.scatter([0.5], [0.5], marker="x", c="k", s=50, zorder=3)
    ax.annotate("chance", (0.5, 0.5), textcoords="offset points", xytext=(-34, -14),
                fontsize=8, c="gray")
    ax.set_xlabel("Specificity (P(normal | normal))")
    ax.set_ylabel("Sensitivity (P(abnormal | abnormal))")
    ax.set_xlim(-0.06, 1.08)
    ax.set_ylim(0, 1)
    ax.set_title("T1 operating points: overcall ↔ undercall spectrum", fontsize=11)
    ax.scatter([], [], marker="o", c=C_API, s=60, label="commercial API")
    ax.scatter([], [], marker="s", c=C_OPEN, s=70, label="open-weight, self-hosted")
    ax.legend(fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    fig.savefig(OUT / "fig2_t1_bias_spectrum.png")
    plt.close(fig)


# ---------------- Fig4 ----------------
def fig4():
    shares, uniqs, names, kinds = [], [], [], []
    for m, d, _, kind in MODELS:
        rs = [r for r in D[m] if r["task"] == "T3" and r.get("parsed_answer") is not None]
        c = Counter(tuple(r["parsed_answer"]) for r in rs)
        shares.append(100 * c.most_common(1)[0][1] / len(rs))
        uniqs.append(len(c))
        names.append(d)
        kinds.append(kind)
    order = np.argsort(shares)
    shares = [shares[i] for i in order]
    names = [names[i] for i in order]
    uniqs = [uniqs[i] for i in order]
    kinds = [kinds[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.barh(names, shares, color=[C_API if k == "api" else C_OPEN for k in kinds])
    for b, u, s in zip(bars, uniqs, shares):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{s:.0f}%",
                va="center", fontsize=8.5)
    ax.axvline(6, ls="--", c="crimson", lw=1.2, label="GT majority combination (6%)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_xlabel("Share of the single most frequent answer (%) over 750 distinct fractures")
    ax.set_xlim(0, 112)
    ax.set_title("T3 AO-classification: answer collapse across 11 models", fontsize=11)
    ax.barh([], [], color=C_API, label="_")
    fig.savefig(OUT / "fig4_t3_collapse.png")
    plt.close(fig)


# ---------------- Fig5 ----------------
def fig5():
    picks = ["ling-3.0-flash-vl", "glm-4.6v", "qwen3-vl-flash", "gemma-4-e4b"]
    titles = {
        "ling-3.0-flash-vl": "Ling-3.0-Flash-VL (MAE 33.1)",
        "glm-4.6v": "GLM-4.6V (MAE 50.3, anchored 144mo)",
        "qwen3-vl-flash": "Qwen3-VL-Flash (MAE 42.7)",
        "gemma-4-e4b": "Gemma-4-E4B † (MAE 49.7, anchored 144mo)",
    }
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), sharey=True, sharex=True)
    for ax, m in zip(axes, picks):
        rs = scored(m, "T6")
        g = np.array([float(r["gt_answer"]) for r in rs])
        p = np.array([float(r["parsed_answer"]) for r in rs if isinstance(r.get("parsed_answer"), (int, float))])
        ax.scatter(g[: len(p)], p, s=6, alpha=0.35, c="#4c72b0", edgecolors="none")
        lim = [0, 240]
        ax.plot(lim, lim, ls="--", c="gray", lw=0.9)
        mu = g.mean()
        ax.axhline(mu, c="crimson", lw=1.0, ls=":")
        ax.text(4, mu + 6, f"GT mean {mu:.0f}mo", c="crimson", fontsize=7.2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Ground-truth bone age (months)", fontsize=8.5)
        ax.set_title(f"{chr(97 + picks.index(m))}) " + titles[m], fontsize=8.6)
    axes[0].set_ylabel("Predicted bone age (months)")
    fig.suptitle("T6 bone-age regression: prior anchoring vs. true tracking", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_t6_scatter.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    fig1()
    fig2()
    fig4()
    fig5()
    print("done ->", OUT)
