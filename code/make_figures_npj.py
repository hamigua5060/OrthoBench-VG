#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regenerate Figures 1-6 to npj Digital Medicine production standards.

- 300 dpi PNG (RGB, white background, no alpha) for the manuscript draft
- 600 dpi TIFF (RGB, LZW) for production
- panel labels bold lowercase (a, b, c), colour-blind-safe palette
- Figure 7 is intentionally not touched.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

HERE = Path(__file__).resolve().parent
import paths
RUNS = paths.RUNS
NEW_RUNS = paths.NEW_RUNS
OUT = paths.MAIN_FIGS
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#D55E00"
GRAY = "#666666"
LIGHT_GRAY = "#B0B0B0"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODELS = [
    ("qwen3-vl-flash", "Qwen3-VL-Flash", RUNS, "api"),
    ("qwen3-vl-plus", "Qwen3-VL-Plus", RUNS, "api"),
    ("glm-4.6v", "GLM-4.6V", RUNS, "api"),
    ("glm-4.5v", "GLM-4.5V", RUNS, "api"),
    ("ernie-4.5-turbo-vl", "ERNIE-4.5-Turbo-VL", RUNS, "api"),
    ("deepseek-flash", "DeepSeek-V4.1-Flash", RUNS, "api"),
    ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL", RUNS, "api"),
    ("gemma-4-e4b", "Gemma-4-E4B †", NEW_RUNS, "open"),
    ("gemma-4-e2b", "Gemma-4-E2B †", NEW_RUNS, "open"),
    ("medgemma-1.5-4b", "MedGemma-1.5-4B †", NEW_RUNS, "open"),
    ("lfm2.5-vl-3b", "LFM2.5-VL-3B †", NEW_RUNS, "open"),
]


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


D = {m: load(root, m) for m, _, root, _ in MODELS}


def scored(m, task, **kw):
    rows = [r for r in D[m] if r["task"] == task and r.get("score") is not None]
    for k, v in kw.items():
        rows = [r for r in rows if r.get(k) == v]
    return rows


def t1_acc(m):
    rows = scored(m, "T1")
    return sum(r["score"]["exact"] for r in rows) / max(1, len(rows))


def t2_f1(m):
    rows = scored(m, "T2")
    tp = sum(1 for r in rows for v in r["score"].get("matched_ious", []) if v >= 0.5)
    n_pred = sum(r["score"]["n_pred"] for r in rows)
    n_gt = sum(r["score"]["n_gt"] for r in rows)
    fp, fn = n_pred - tp, n_gt - tp
    p = tp / (tp + fp) if tp + fp else 1.0
    q = tp / (tp + fn) if tp + fn else 1.0
    return 2 * p * q / (p + q) if p + q else 0.0


def t3_f1(m):
    rows = scored(m, "T3")
    return sum(r["score"]["f1"] for r in rows) / max(1, len(rows))


def qwk(m):
    import sys
    sys.path.insert(0, str(HERE))
    from stats_v3 import quadratic_weighted_kappa
    pairs = [(int(r["gt_answer"]), r["parsed_answer"]) for r in scored(m, "T4")
             if isinstance(r.get("parsed_answer"), int)]
    return quadratic_weighted_kappa(pairs) or 0.0


def t5_count(m):
    rows = scored(m, "T5", answer_type="integer")
    return sum(r["score"]["exact"] for r in rows) / max(1, len(rows))


def t5_level(m):
    rows = scored(m, "T5", answer_type="classification")
    return sum(r["score"]["exact"] for r in rows) / max(1, len(rows))


def mae(m):
    rows = scored(m, "T6")
    return sum(r["score"]["abs_err"] for r in rows) / max(1, len(rows))


def save(fig, stem):
    png = OUT / f"{stem}.png"
    tif = OUT / f"{stem}.tif"
    fig.savefig(png, dpi=400, facecolor="white", transparent=False)
    fig.savefig(tif, dpi=600, facecolor="white", transparent=False,
                pil_kwargs={"compression": "tiff_lzw"})
    for p, dpi in ((png, 400), (tif, 600)):
        im = Image.open(p).convert("RGB")
        kw = {"dpi": (dpi, dpi)}
        if p.suffix == ".tif":
            kw["compression"] = "tiff_lzw"
        im.save(p, **kw)
    plt.close(fig)
    print("wrote", png.name, "+", tif.name)


def panel(ax, letter, x=0.0, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ Figure 1
def fig1():
    columns = [
        ("T1 acc.", t1_acc, "{:.1%}", False),
        ("T2 mF1@0.5", t2_f1, "{:.3f}", False),
        ("T3 set-F1", t3_f1, "{:.3f}", False),
        ("T4 QWK", qwk, "{:.2f}", False),
        ("T5 counting", t5_count, "{:.1%}", False),
        ("T5 level", t5_level, "{:.1%}", False),
        ("T6 MAE (mo)", mae, "{:.1f}", True),
    ]
    M = np.zeros((len(MODELS), len(columns)))
    raw = [[""] * len(columns) for _ in MODELS]
    for j, (_, fn, fmt, lower_better) in enumerate(columns):
        vals = [fn(m) for m, _, _, _ in MODELS]
        for i, v in enumerate(vals):
            raw[i][j] = fmt.format(v)
        lo, hi = min(vals), max(vals)
        if hi == lo:
            M[:, j] = 0.5
        elif lower_better:
            M[:, j] = 1 - (np.array(vals) - lo) / (hi - lo)
        else:
            M[:, j] = (np.array(vals) - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(columns)), [c[0] for c in columns], rotation=22, ha="right")
    ax.set_yticks(range(len(MODELS)), [d for _, d, _, _ in MODELS])
    ax.tick_params(length=0)
    for i in range(len(MODELS)):
        for j in range(len(columns)):
            best = M[i, j] == 1.0
            ax.text(j, i, raw[i][j], ha="center", va="center", fontsize=7.0,
                    color="white" if M[i, j] < 0.55 else "black",
                    fontweight="bold" if best else "normal")
    n_api = sum(1 for *_, kind in MODELS if kind == "api")
    ax.axhline(n_api - 0.5, color="white", lw=2.0)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Normalized score (column best = 1.0)\nT6: lower MAE is better", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("OrthoBench-VG leaderboard: 11 models, 6 tasks / 7 metrics\n"
                 "non-thinking protocol; † open-weight, self-hosted (bf16)",
                 fontsize=8.2, pad=8)
    save(fig, "fig1_leaderboard_heatmap")


# ------------------------------------------------------------------ Figure 2
def fig2():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    pts = {}
    for m, d, _, kind in MODELS:
        rows = scored(m, "T1")
        ab = [r for r in rows if r["score"]["gt_label"] == "abnormal"]
        no = [r for r in rows if r["score"]["gt_label"] == "normal"]
        sens = sum(1 for r in ab if r["score"]["pred_label"] == "abnormal") / len(ab)
        spec = sum(1 for r in no if r["score"]["pred_label"] == "normal") / len(no)
        pts[d] = (spec, sens, kind)
        ax.scatter([spec], [sens], s=48 if kind == "api" else 58,
                   marker="o" if kind == "api" else "s",
                   c=BLUE if kind == "api" else ORANGE,
                   edgecolors="white", linewidths=0.7, zorder=3)

    offsets = {
        "ERNIE-4.5-Turbo-VL": (-9, 12, True, "right"),
        "DeepSeek-V4.1-Flash": (-9, -16, True, "right"),
        "LFM2.5-VL-3B †": (9, -15, False, "left"),
        "GLM-4.5V": (3, 11, False, "center"),
        "Qwen3-VL-Flash": (9, 8, False, "left"),
        "Gemma-4-E4B †": (0, -24, True, "center"),
        "Ling-3.0-Flash-VL": (10, 10, False, "left"),
        "Gemma-4-E2B †": (9, 0, False, "left"),
        "MedGemma-1.5-4B †": (-9, 0, True, "right"),
    }
    for d, (x, y, _) in pts.items():
        if d in ("GLM-4.6V", "Qwen3-VL-Plus"):
            continue
        dx, dy, arrow, ha = offsets.get(d, (7, -3, False, "left"))
        ax.annotate(d, (x, y), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.0, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY) if arrow else None)
    # the two models overlap almost exactly; one combined label avoids crossing leaders
    ax.annotate("GLM-4.6V /\nQwen3-VL-Plus", (0.19, 0.89), textcoords="offset points",
                xytext=(-78, 30), fontsize=7.0, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY))
    ax.plot([0, 1], [0, 1], ls="--", c=GRAY, lw=0.7, zorder=1)
    ax.scatter([0.5], [0.5], marker="x", c="black", s=32, zorder=3)
    ax.annotate("chance", (0.5, 0.5), textcoords="offset points", xytext=(-26, -13),
                fontsize=6.8, c=GRAY)
    ax.set_xlabel("Specificity  P(normal | normal)", fontsize=8)
    ax.set_ylabel("Sensitivity  P(abnormal | abnormal)", fontsize=8)
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(0, 1.03)
    ax.set_title("T1 operating points: overcall–undercall spectrum", fontsize=8.8, pad=8)
    ax.scatter([], [], marker="o", c=BLUE, s=32, label="commercial API")
    ax.scatter([], [], marker="s", c=ORANGE, s=38, label="open-weight, self-hosted")
    ax.legend(fontsize=6.8, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    save(fig, "fig2_t1_bias_spectrum")


# ------------------------------------------------------------------ Figure 3
def fig3():
    picks = ["qwen3-vl-flash", "ernie-4.5-turbo-vl", "ling-3.0-flash-vl"]
    titles = {
        "qwen3-vl-flash": "Qwen3-VL-Flash",
        "ernie-4.5-turbo-vl": "ERNIE-4.5-Turbo-VL",
        "ling-3.0-flash-vl": "Ling-3.0-Flash-VL",
    }
    sets = [{r["id"] for r in scored(m, "T4") if isinstance(r.get("parsed_answer"), int)}
            for m in picks]
    common = set.intersection(*sets)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    im = None
    for k, (ax, m) in enumerate(zip(axes, picks)):
        rows = [r for r in scored(m, "T4")
                if r["id"] in common and isinstance(r.get("parsed_answer"), int)]
        cm = np.zeros((5, 5), dtype=int)
        for r in rows:
            cm[int(r["gt_answer"]), r["parsed_answer"]] += 1
        row_sum = cm.sum(axis=1, keepdims=True)
        cmn = np.divide(cm * 100.0, row_sum, out=np.zeros_like(cm, dtype=float),
                        where=row_sum > 0)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center",
                            fontsize=5.9, color="white" if cmn[i, j] > 62 else "black")
        ax.set_xticks(range(5), range(5), fontsize=6.4)
        ax.set_yticks(range(5), range(5), fontsize=6.4)
        ax.set_xlabel("Predicted KL grade", fontsize=7.2)
        if k == 0:
            ax.set_ylabel("True KL grade", fontsize=7.2)
        ax.set_title(f"{titles[m]}\nQWK {qwk(m):.2f}", fontsize=7.3, pad=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        panel(ax, chr(97 + k), x=-0.02, y=1.02)
    fig.subplots_adjust(wspace=0.28, right=0.86)
    cax = fig.add_axes([0.885, 0.22, 0.014, 0.58])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row-normalized share (%)", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.2)
    save(fig, "fig3_t4_confusion")


# ------------------------------------------------------------------ Figure 4
def fig4():
    shares, names, kinds = [], [], []
    for m, d, _, kind in MODELS:
        rows = [r for r in D[m] if r["task"] == "T3" and r.get("parsed_answer") is not None]
        c = Counter(tuple(r["parsed_answer"]) for r in rows)
        shares.append(100 * c.most_common(1)[0][1] / len(rows))
        names.append(d)
        kinds.append(kind)
    order = np.argsort(shares)
    shares = [shares[i] for i in order]
    names = [names[i] for i in order]
    kinds = [kinds[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    bars = ax.barh(names, shares, color=[BLUE if k == "api" else ORANGE for k in kinds],
                   height=0.72)
    for b, s in zip(bars, shares):
        ax.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{s:.0f}%",
                va="center", fontsize=7.0)
    ax.axvline(6, ls="--", c="#333333", lw=0.9)
    ax.set_xlabel("Share of the single most frequent answer (%) over 750 fractures",
                  fontsize=8)
    ax.set_xlim(0, 112)
    ax.set_title("T3 AO classification: answer collapse across 11 models",
                 fontsize=8.8, pad=8)
    handles = [Patch(facecolor=BLUE, label="commercial API"),
               Patch(facecolor=ORANGE, label="open-weight, self-hosted"),
               Line2D([0], [0], color="#333333", ls="--", lw=0.9,
                      label="GT majority combination (6%)")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.8,
              handlelength=1.4, borderaxespad=0.4)
    save(fig, "fig4_t3_collapse")


# ------------------------------------------------------------------ Figure 5
def fig5():
    picks = [
        ("ling-3.0-flash-vl", "Ling-3.0-Flash-VL", 33.1),
        ("glm-4.6v", "GLM-4.6V", 50.3),
        ("qwen3-vl-flash", "Qwen3-VL-Flash", 42.7),
        ("gemma-4-e4b", "Gemma-4-E4B †", 49.7),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for k, (ax, (m, title, mae_val)) in enumerate(zip(axes, picks)):
        rows = scored(m, "T6")
        pairs = [(float(r["gt_answer"]), float(r["parsed_answer"])) for r in rows
                 if isinstance(r.get("parsed_answer"), (int, float))]
        g = np.array([p[0] for p in pairs])
        p = np.array([p[1] for p in pairs])
        ax.scatter(g, p, s=8, alpha=0.42, c=BLUE, edgecolors="none")
        lim = [0, 240]
        ax.plot(lim, lim, ls="--", c=GRAY, lw=0.7, label="identity")
        mu = g.mean()
        ax.axhline(mu, c="#333333", lw=0.8, ls=":", label="GT mean")
        ax.text(4, mu + 7, f"GT mean {mu:.0f} mo", c="#333333", fontsize=6.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"{title}\nMAE {mae_val:.1f} mo", fontsize=7.6, pad=8)
        panel(ax, chr(97 + k), x=-0.02, y=1.02)
        if k >= 2:
            ax.set_xlabel("Ground-truth bone age (months)", fontsize=7.5)
        if k % 2 == 0:
            ax.set_ylabel("Predicted bone age (months)", fontsize=7.5)
    handles = [Line2D([0], [0], color=GRAY, ls="--", lw=0.7, label="identity"),
               Line2D([0], [0], color="#333333", ls=":", lw=0.8, label="GT mean")]
    axes[0].legend(handles=handles, fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save(fig, "fig5_t6_scatter")


# ------------------------------------------------------------------ Figure 6
def fig6():
    stats_dir = paths.STATS
    models6 = [
        ("DeepSeek-V4.1-Flash", "deepseek-flash"),
        ("GLM-4.6V", "glm-4.6v"),
        ("GLM-4.5V", "glm-4.5v"),
        ("ERNIE-4.5-Turbo-VL", "ernie-4.5-turbo-vl"),
        ("Qwen3-VL-Plus", "qwen3-vl-plus"),
        ("Ling-3.0-Flash-VL", "ling-3.0-flash-vl"),
    ]
    s2 = {d: json.load(open(stats_dir / f"iiu_{m}_S2-textonly.json", encoding="utf-8"))["by_task"]
          for d, m in models6}
    gaps = {m: json.load(open(stats_dir / f"gap_{m}_T3T6-rep.json", encoding="utf-8"))
            for m in ("qwen3-vl-plus", "glm-4.6v")}

    fig = plt.figure(figsize=(7.2, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.62, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    ys = np.arange(len(models6))

    # a) T3 set-F1
    for i, (d, _) in enumerate(models6):
        t3 = s2[d]["T3"]
        xi, xa = t3["setf1_intact"], t3["setf1_arm"]
        ax_a.plot([xi, xa], [i, i], color=LIGHT_GRAY, lw=0.9, zorder=1)
        ax_a.scatter([xi], [i], s=26, c=BLUE, zorder=2)
        ax_a.scatter([xa], [i], s=26, c=ORANGE, zorder=3)
        ax_a.text(max(xi, xa) + 0.004, i, f"{xi:.3f}→{xa:.3f}", va="center",
                  fontsize=6.2, color="#333333")
    ax_a.set_yticks(ys, [d for d, _ in models6], fontsize=6.8)
    ax_a.set_xlabel("T3 set-F1 (blue: intact; orange: image removed)", fontsize=7.0)
    ax_a.set_xlim(0.16, 0.275)
    ax_a.margins(y=0.18)
    ax_a.set_title("T3 fracture classification", fontsize=8.3, pad=10)
    panel(ax_a, "a", y=1.04)

    # b) T6 MAE
    for i, (d, _) in enumerate(models6):
        t6 = s2[d]["T6"]
        xi, xa = t6["mae_intact"], t6["mae_arm"]
        ax_b.plot([xi, xa], [i, i], color=LIGHT_GRAY, lw=0.9, zorder=1)
        ax_b.scatter([xi], [i], s=26, c=BLUE, zorder=2)
        ax_b.scatter([xa], [i], s=26, c=ORANGE, zorder=3)
        ax_b.text(max(xi, xa) + 2, i, f"{xa:.1f} mo; Δ{t6['abs_danchor']:.0f}",
                  va="center", fontsize=6.2, color="#333333")
    ax_b.set_yticks(ys, ["" for _ in models6])
    ax_b.set_xlabel("T6 MAE (mo); Δ = median shift", fontsize=7.0)
    ax_b.set_xlim(20, 148)
    ax_b.margins(y=0.18)
    ax_b.set_title("T6 bone age", fontsize=8.3, pad=10)
    panel(ax_b, "b", y=1.04)

    # c) repeat-run stability
    w = 0.34
    for k, (m, lab) in enumerate((("qwen3-vl-plus", "Qwen3-VL-Plus"),
                                  ("glm-4.6v", "GLM-4.6V"))):
        g = gaps[m]
        for jx, task in enumerate(("T3", "T6")):
            v = g["by_task"][task]
            rate = v["rate"] * 100
            lo = rate - v["wilson95"][0] * 100
            hi = v["wilson95"][1] * 100 - rate
            x = k + (jx - 0.5) * w
            ax_c.bar(x, rate, width=w * 0.88, color=BLUE if task == "T3" else ORANGE,
                     yerr=[[lo], [hi]], capsize=2.2,
                     error_kw=dict(lw=0.7, ecolor="#333333"))
            ax_c.text(x, rate + hi + 3.0, f"{rate:.1f}%", ha="center", fontsize=6.5)
    ax_c.set_xticks([0, 1], ["Qwen3-VL-Plus", "GLM-4.6V"], fontsize=7.2)
    ax_c.set_ylabel("Items stable across K = 3 runs (%)", fontsize=7.2)
    ax_c.set_ylim(0, 118)
    ax_c.set_title("Repeat-run stability, T3 vs T6 (Wilson 95% CI)", fontsize=8.3, pad=10)
    panel(ax_c, "c", x=-0.02, y=1.02)
    ax_c.legend(handles=[Patch(facecolor=BLUE, label="T3 classification"),
                         Patch(facecolor=ORANGE, label="T6 bone age")],
                loc="upper right", frameon=False, fontsize=6.8)

    for ax in (ax_a, ax_b, ax_c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    save(fig, "fig6_perturbation_stability")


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
    fig6()
