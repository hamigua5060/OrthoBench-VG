#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 6: perturbation arms and repeat sampling (all values are read from the files in derived/stats/).
(Numbering: this figure closes Results and appears before the overview figure in Methods, hence Fig. 6;
the overview appears last, in Methods, as Fig. 7. make_figures.py::fig7 draws an early draft of it; the final version is in figures/fig7/.)
a) T3 set-F1, intact vs no image (dumbbell plot); b) T6 MAE, intact vs no image (dumbbell plot);
c) T3/T6 stability over three repeat runs + Wilson 95% CI (the two repeat-sampled columns).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
import paths

import sys

if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)
QS = paths.STATS
OUT = paths.INTERMEDIATE_FIGS
OUT.mkdir(exist_ok=True)

MODELS = [("DeepSeek-V4.1-Flash", "deepseek-flash"), ("GLM-4.6V", "glm-4.6v"),
          ("GLM-4.5V", "glm-4.5v"),
          ("ERNIE-4.5-Turbo-VL", "ernie-4.5-turbo-vl"), ("qwen3-vl-plus", "qwen3-vl-plus"),
          ("Ling-3.0-Flash-VL", "ling-3.0-flash-vl")]
C_INTACT, C_ARM = "#4c72b0", "#dd8452"

def j(p):
    return json.load(open(p, encoding="utf-8"))

# ---- data ----
s2 = {d: j(QS / f"iiu_{m}_S2-textonly.json")["by_task"] for d, m in MODELS}
gaps = {m: j(QS / f"gap_{m}_T3T6-rep.json") for m in ("qwen3-vl-plus", "glm-4.6v")}

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))

# ---- a) T3 set-F1 ----
ax = axes[0]
ys = np.arange(len(MODELS))
for i, (d, m) in enumerate(MODELS):
    t3 = s2[d]["T3"]
    xi, xa = t3["setf1_intact"], t3["setf1_arm"]
    ax.plot([xi, xa], [i, i], color="#999", lw=1.2, zorder=1)
    ax.scatter([xi], [i], s=42, c=C_INTACT, zorder=2, label="intact image" if i == 0 else None)
    ax.scatter([xa], [i], s=42, c=C_ARM, zorder=3, label="image removed" if i == 0 else None)
    ax.annotate(f"{xi:.3f}", (xi, i), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7, color=C_INTACT)
    ax.annotate(f"{xa:.3f}", (xa, i), xytext=(0, -11), textcoords="offset points",
                ha="center", fontsize=7, color=C_ARM)
ax.set_yticks(ys, [d for d, _ in MODELS], fontsize=8)
ax.set_xlabel("T3 set-F1", fontsize=9)
ax.set_xlim(0.16, 0.27)
ax.margins(y=0.22)
ax.legend(fontsize=7.5, loc="upper right", frameon=False)
ax.set_title("a) T3 classification: score is image-free\n(no-image collapse 96.5–100%)", fontsize=9)

# ---- b) T6 MAE ----
ax = axes[1]
for i, (d, m) in enumerate(MODELS):
    t6 = s2[d]["T6"]
    xi, xa = t6["mae_intact"], t6["mae_arm"]
    ax.plot([xi, xa], [i, i], color="#999", lw=1.2, zorder=1)
    ax.scatter([xi], [i], s=42, c=C_INTACT, zorder=2)
    ax.scatter([xa], [i], s=42, c=C_ARM, zorder=3)
    ax.annotate(f"{t6['abs_danchor']:.0f}mo", (xa, i), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=7, color="#555")
ax.set_yticks(ys, [d for d, _ in MODELS], fontsize=8)
ax.set_xlabel("T6 mean absolute error (months)", fontsize=9)
ax.set_xlim(20, 125)
ax.set_title("b) T6 bone age: anchor drifts without image\n(grey = |Δ median|)", fontsize=9)

# ---- c) stability ----
ax = axes[2]
w = 0.34
for k, (m, lab) in enumerate((("qwen3-vl-plus", "qwen3-vl-plus"), ("glm-4.6v", "GLM-4.6V"))):
    g = gaps[m]
    for jx, task in enumerate(("T3", "T6")):
        v = g["by_task"][task]
        rate = v["rate"] * 100
        lo = rate - v["wilson95"][0] * 100
        hi = v["wilson95"][1] * 100 - rate
        x = k + (jx - 0.5) * w
        ax.bar(x, rate, width=w * 0.9, color=C_INTACT if task == "T3" else C_ARM,
               yerr=[[lo], [hi]], capsize=3, error_kw=dict(lw=1.0, ecolor="#333"))
        ax.annotate(f"{rate:.1f}%", (x, rate), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7.5)
ax.axhline(25, ls=":", c="gray", lw=0.8)
ax.text(1.42, 26.5, "25% random (4-choice)", fontsize=6.5, color="gray")
ax.set_xticks([0, 1], ["qwen3-vl-plus", "GLM-4.6V"], fontsize=8.5)
ax.set_ylabel("Items stable across K = 3 runs (%)", fontsize=9)
ax.set_ylim(0, 118)
ax.text(0.985, 0.965, "conf.–stability gap:\n44.2% / 46.4%", transform=ax.transAxes,
        ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f5f0e6", ec="#bbb", lw=0.7))
ax.set_title("c) Repeat-sampling stability, T3 vs T6\n(Wilson 95% CI)", fontsize=9)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig6_perturbation_stability.png", dpi=200)
fig.savefig(OUT / "fig6_perturbation_stability.pdf")
plt.close(fig)
print("written:", OUT / "fig6_perturbation_stability.png")
