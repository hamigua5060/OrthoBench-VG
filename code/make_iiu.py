#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IIU profile analysis: paired perturbation arm vs intact arm (the existing lite-base records).

Output for each model × arm × task:
  - binary tasks (T1/T4/T5-count/S4): intact accuracy p_i, arm accuracy p_a, IIU=p_i-p_a,
    normalised IIU=(p_i-p_a)/(1-p_a), paired exact McNemar test
  - T3: set-F1 (mean over items), exact_set rate, collapse share (modal-answer share), flip rate
  - T2: pooled micro-F1@0.5, mean matched IoU, flip rate (change in number or set of predicted boxes)
  - T6: MAE, median prediction, |Δanchor| = |difference of medians|, change in in-band rate, paired Wilcoxon (abs_err)
  - all tasks: answer flip rate (per-item comparison of serialised parsed_answer) + Wilson 95% CI
  - Holm correction within each test family (task × arm)

Usage:
  python make_iiu.py --model qwen3-vl-flash --arm S2-textonly
  python make_iiu.py --all            # all models × all arms with records
Output: derived/stats/iiu_<model>_<arm>.{json,md}; with --all also the summary derived/stats/iiu_summary.md
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import stats_v3 as st

HERE = Path(__file__).parent
import paths
RUNS = paths.RUNS
OUT = paths.STATS

MODELS = {  # directory name -> name in the paper
    "qwen3-vl-flash": "qwen3-vl-flash", "qwen3-vl-plus": "qwen3-vl-plus",
    "glm-4.6v": "GLM-4.6V", "glm-4.5v": "GLM-4.5V",
    "ernie-4.5-turbo-vl": "ERNIE-4.5-Turbo-VL", "deepseek-flash": "DeepSeek-V4.1-Flash",
    "ling-3.0-flash-vl": "Ling-3.0-Flash-VL",
}
ARMS = ["S1-occlude-lesion", "S1-occlude-random", "S2-textonly", "S4-grid", "S3-P2-mcq"]
BAND = (106.2, 130.2)


def load_jsonl(p: Path) -> list:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def sval(v):
    """Serialise parsed_answer (stable for lists and dicts)."""
    return json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else str(v)


def wilson(k, n):
    if n == 0:
        return (None, None)
    lo, hi = st.wilson_ci(k, n)
    return (round(lo * 100, 1), round(hi * 100, 1))


def kl_div(pa: Counter, pb: Counter) -> float | None:
    """Symmetrised KL (KL form of the Jensen-Shannon distance) of two empirical distributions against their average."""
    supp = set(pa) | set(pb)
    na, nb = sum(pa.values()), sum(pb.values())
    if not na or not nb:
        return None
    m = {k: (pa.get(k, 0) / na + pb.get(k, 0) / nb) / 2 for k in supp}
    def kl(p_counts, n):
        s = 0.0
        for k in supp:
            p = p_counts.get(k, 0) / n
            if p > 0:
                s += p * math.log(p / m[k])
        return s
    return 0.5 * (kl(pa, na) + kl(pb, nb))  # nats


def qwk(pairs):
    return st.quadratic_weighted_kappa(pairs)


def analyse_pair(intact: list, arm: list, arm_name: str) -> dict:
    """intact and arm are record lists of one task, paired by pair_id <-> id."""
    if arm_name == "S4-grid":
        # S4 is a reformatted nine-cell localisation task (not a same-format perturbation) and cannot be compared with the intact box answers:
        # report grid accuracy and the cell distribution only, no IIU / flip rate
        ok = [r for r in arm if r.get("score") and "exact" in r["score"]]
        d = {"arm": arm_name, "n_paired": len(ok),
             "note": "S4 is a reformatted task (1 of 9 cells) without a same-format intact arm; IIU and flip rate are not computed"}
        if ok:
            k = sum(r["score"]["exact"] for r in ok)
            d["grid_acc"] = round(k / len(ok), 4)
            d["grid_acc_ci"] = wilson(k, len(ok))
            from collections import Counter as _C
            dist = _C((r["score"].get("pred_cell") or "?") for r in ok)
            d["cell_dist_top"] = dist.most_common(3)
        return d
    ia = {r.get("pair_id") or r["id"]: r for r in intact if r.get("parsed_answer") is not None or r.get("score")}
    aa = {r.get("pair_id") or r["id"]: r for r in arm if r.get("parsed_answer") is not None or r.get("score")}
    keys = sorted(set(ia) & set(aa))
    d = {"arm": arm_name, "n_paired": len(keys)}
    if not keys:
        return d
    tasks = {ia[k]["task"] for k in keys}
    d["task"] = sorted(tasks)
    t = sorted(tasks)[0]
    iv = [ia[k] for k in keys]
    av = [aa[k] for k in keys]

    # flip rate (per-item answer comparison; T2 compares box counts and serialised box sets)
    if t == "T2":
        flip = sum(1 for i, a in zip(iv, av)
                   if sval(i["parsed_answer"]) != sval(a["parsed_answer"]))
    else:
        flip = sum(1 for i, a in zip(iv, av)
                   if sval(i["parsed_answer"]) != sval(a["parsed_answer"]))
    d["flip_rate"] = round(flip / len(keys), 4)
    d["flip_ci"] = wilson(flip, len(keys))

    def exact(r):
        sc = r.get("score") or {}
        if "exact" in sc:
            return int(bool(sc["exact"]))
        if "exact_set" in sc:
            return int(bool(sc["exact_set"]))
        return None

    if t in ("T1", "T4", "T5"):  # binary-accuracy tasks (T5 level items also have score.exact)
        ki, ka = sum(exact(i) or 0 for i in iv), sum(exact(a) or 0 for a in av)
        ni = sum(1 for i in iv if exact(i) is not None)
        na_ = sum(1 for a in av if exact(a) is not None)
        pi, pa = ki / ni, ka / na_
        d.update({"p_intact": round(pi, 4), "p_arm": round(pa, 4),
                  "iiu": round(pi - pa, 4)})
        if pa < 1:
            d["iiu_norm"] = round((pi - pa) / (1 - pa), 4)
        # McNemar (paired binary; only items scored in both arms)
        both = [(exact(i), exact(a)) for i, a in zip(iv, av) if exact(i) is not None and exact(a) is not None]
        b = sum(1 for x, y in both if x and not y)
        c = sum(1 for x, y in both if y and not x)
        d["mcnemar"] = {"b": b, "c": c, **st.mcnemar_exact(b, c)}
        if t == "T4":
            d["qwk_intact"] = qwk([(int(i["gt_answer"]), i["parsed_answer"]) for i in iv
                                   if isinstance(i["parsed_answer"], int)])
            d["qwk_arm"] = qwk([(int(a["gt_answer"]), a["parsed_answer"]) for a in av
                                if isinstance(a["parsed_answer"], int)])
        if t == "T5":
            d["kl_sym"] = round(v, 5) if (v := kl_div(Counter(sval(i["parsed_answer"]) for i in iv),
                                                      Counter(sval(a["parsed_answer"]) for a in av))) is not None else None
            # POR difference
            def por(recs):
                el = [r for r in recs if isinstance(r.get("parsed_answer"), int)
                      and int(r["gt_answer"]) <= 20]
                k = sum(1 for r in el if r["parsed_answer"] >= 23)
                return (k, len(el), round(k / len(el), 4) if el else None)
            ki5, ni5, pi5 = por(iv)
            ka5, na5, pa5 = por(av)
            d["por"] = {"intact": f"{ki5}/{ni5}={pi5}", "arm": f"{ka5}/{na5}={pa5}"}
    elif t == "T3":
        def f1m(recs):
            v = [r["score"]["f1"] for r in recs if r.get("score") and "f1" in r["score"]]
            return round(sum(v) / len(v), 4) if v else None
        def modal(recs):
            vals = [sval(r["parsed_answer"]) for r in recs if r.get("parsed_answer") is not None]
            top, cnt = Counter(vals).most_common(1)[0] if vals else (None, 0)
            return top.strip('"[]')[:40], round(cnt / len(vals), 4) if vals else None
        d["setf1_intact"], d["setf1_arm"] = f1m(iv), f1m(av)
        d["collapse_intact"], d["collapse_arm"] = modal(iv), modal(av)
        ki = sum(exact(i) or 0 for i in iv)
        ka = sum(exact(a) or 0 for a in av)
        d["exactset_intact"] = round(ki / len(iv), 4)
        d["exactset_arm"] = round(ka / len(av), 4)
    elif t == "T2":
        def mf1(recs):
            tp = sum(1 for r in recs for v in (r.get("score") or {}).get("matched_ious", []) if v >= 0.5)
            npd = sum((r.get("score") or {}).get("n_pred", 0) for r in recs)
            ngt = sum((r.get("score") or {}).get("n_gt", 0) for r in recs)
            fp, fn = npd - tp, ngt - tp
            prec = tp / (tp + fp) if tp + fp else 1.0
            rec_ = tp / (tp + fn) if tp + fn else 1.0
            return round(2 * prec * rec_ / (prec + rec_), 4) if prec + rec_ else 0.0
        def mio(recs):
            v = [x for r in recs for x in (r.get("score") or {}).get("matched_ious", [])]
            return round(sum(v) / len(v), 4) if v else None
        d["microf1_intact"], d["microf1_arm"] = mf1(iv), mf1(av)
        d["matched_iou_intact"], d["matched_iou_arm"] = mio(iv), mio(av)
    elif t == "T6":
        def mae(recs):
            v = [r["score"]["abs_err"] for r in recs if r.get("score") and "abs_err" in r["score"]]
            return round(sum(v) / len(v), 2) if v else None
        def med(recs):
            v = sorted(float(r["parsed_answer"]) for r in recs if isinstance(r.get("parsed_answer"), (int, float)))
            if not v:
                return None
            n = len(v)
            return round((v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2), 1)
        def inband(recs):
            el = [r for r in recs if isinstance(r.get("parsed_answer"), (int, float))
                  and not (BAND[0] <= float(r["gt_answer"]) <= BAND[1])]
            k = sum(1 for r in el if BAND[0] <= float(r["parsed_answer"]) <= BAND[1])
            return (k, len(el))
        d["mae_intact"], d["mae_arm"] = mae(iv), mae(av)
        mi_, ma_ = med(iv), med(av)
        d["median_intact"], d["median_arm"] = mi_, ma_
        if mi_ is not None and ma_ is not None:
            d["abs_danchor"] = round(abs(mi_ - ma_), 1)
        ki6, ni6 = inband(iv)
        ka6, na6 = inband(av)
        d["inband_intact"] = f"{ki6}/{ni6}"
        d["inband_arm"] = f"{ka6}/{na6}"
        vi = [i["score"]["abs_err"] for i in iv if i.get("score") and "abs_err" in i["score"]]
        va = [a["score"]["abs_err"] for a in av if a.get("score") and "abs_err" in a["score"]]
        n = min(len(vi), len(va))
        if n:
            d["wilcoxon"] = st.wilcoxon_signed_rank(vi[:n], va[:n])
    if t in ("T1", "T4"):
        d["kl_sym"] = round(v, 5) if (v := kl_div(Counter(sval(i["parsed_answer"]) for i in iv),
                                                  Counter(sval(a["parsed_answer"]) for a in av))) is not None else None
    return d


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, v)
        adj[idx] = prev
    return adj


def run(model: str, arm: str) -> dict | None:
    intact = load_jsonl(RUNS / model / "records" / "OrthoBench-VG-lite-base.jsonl")
    armrecs = load_jsonl(RUNS / model / "records" / f"{arm}-base.jsonl")
    if not intact or not armrecs:
        return None
    res = {"model": MODELS.get(model, model), "arm": arm}
    tests = []
    by_task = {}
    for t in ("T1", "T2", "T3", "T4", "T5", "T6"):
        a_t = [r for r in armrecs if r["task"] == t]
        if not a_t:
            continue
        i_t = [r for r in intact if r["task"] == t]
        d = analyse_pair(i_t, a_t, arm)
        by_task[t] = d
        if "mcnemar" in d:
            tests.append((f"{t}-mcnemar", d["mcnemar"]["p_value"]))
        if "wilcoxon" in d:
            tests.append((f"{t}-wilcoxon", d["wilcoxon"]["p_value"]))
    if tests:
        padj = holm([p for _, p in tests])
        res["tests_holm"] = {name: {"p_raw": p, "p_holm": round(a, 6)}
                             for (name, p), a in zip(tests, padj)}
    res["by_task"] = by_task
    return res


def fmt(res: dict) -> str:
    L = [f"## {res['model']} × {res['arm']}"]
    L.append("| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |")
    L.append("|---|---|---|---|---|---|---|---|")
    for t, d in res["by_task"].items():
        extra = []
        if "grid_acc" in d:
            L.append(f"| {t} | {d['n_paired']} | — | grid accuracy {d['grid_acc']} {d['grid_acc_ci']} | "
                     f"reformatted task | — | — | top cells: {d.get('cell_dist_top')} |")
            continue
        if "iiu" in d:
            extra.append(f"McNemar p={d['mcnemar']['p_value']}")
        if "qwk_arm" in d:
            extra.append(f"QWK {d['qwk_intact']}→{d['qwk_arm']}")
        if "setf1_arm" in d:
            extra.append(f"setF1 {d['setf1_intact']}→{d['setf1_arm']}; collapse {d['collapse_intact'][1]}→{d['collapse_arm'][1]}")
        if "microf1_arm" in d:
            extra.append(f"mF1 {d['microf1_intact']}→{d['microf1_arm']}; mIoU {d['matched_iou_intact']}→{d['matched_iou_arm']}")
        if "abs_danchor" in d:
            extra.append(f"|Δanchor|={d['abs_danchor']}mo; MAE {d['mae_intact']}→{d['mae_arm']}")
        if "por" in d:
            extra.append(f"POR {d['por']['intact']}→{d['por']['arm']}")
        if "kl_sym" in d:
            extra.append(f"KL={d['kl_sym']}")
        pi = d.get("p_intact", d.get("setf1_intact", d.get("microf1_intact", d.get("mae_intact", ""))))
        pa = d.get("p_arm", d.get("setf1_arm", d.get("microf1_arm", d.get("mae_arm", ""))))
        fr = d.get("flip_rate")
        frs = f"{fr} {d['flip_ci']}" if fr is not None else "— (no parseable pairs)"
        L.append(f"| {t} | {d['n_paired']} | {pi} | {pa} | {d.get('iiu', '')} | {d.get('iiu_norm', '')} | "
                 f"{frs} | {'; '.join(extra)} |")
    if "tests_holm" in res:
        L.append("")
        L.append("Tests after Holm correction:")
        for name, tv in res["tests_holm"].items():
            L.append(f"- {name}: p_raw={tv['p_raw']} → p_holm={tv['p_holm']}")
    return "\n".join(L)


def main():
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="directory name under records/ (e.g. qwen3-vl-flash)")
    ap.add_argument("--arm", default=None, choices=ARMS)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.all:
        found = 0
        lines = ["# IIU profile summary (all models × arms with records)", ""]
        for m in MODELS:
            for a in ARMS:
                r = run(m, a)
                if r is None:
                    continue
                found += 1
                (OUT / f"iiu_{m}_{a}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
                lines.append(fmt(r))
                lines.append("")
        lines.insert(1, f"{found} model × arm combinations. Intact arm = OrthoBench-VG-lite-base (existing records, no new calls).")
        (OUT / "iiu_summary.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"done, {found} combinations -> {OUT / 'iiu_summary.md'}")
        return
    if not args.model or not args.arm:
        sys.exit("need --model and --arm, or --all")
    r = run(args.model, args.arm)
    if r is None:
        sys.exit("records missing: check that records/<model>/records/ holds the intact-arm and the arm jsonl files")
    (OUT / f"iiu_{args.model}_{args.arm}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(fmt(r))


if __name__ == "__main__":
    main()
