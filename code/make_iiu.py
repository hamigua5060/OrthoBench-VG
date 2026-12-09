#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IIU 剖面分析（idea1）：配对扰动臂 vs 完好臂（lite-base 已有记录）。

每 模型 × 臂 × 任务 输出：
  - 二值任务(T1/T4/T5-count/S4)：完好正确率 p_i、臂正确率 p_a、IIU=p_i-p_a、
    归一化 IIU=(p_i-p_a)/(1-p_a)、配对 McNemar 精确检验
  - T3：set-F1(逐条均值)、exact_set 率、塌缩份额(众数答案占比)、翻转率
  - T2：pooled micro-F1@0.5、matched-IoU 均值、翻转率(预测框数或框集变化)
  - T6：MAE、预测中位数、|Δanchor|=|中位数差|、带内率变化、配对 Wilcoxon(abs_err)
  - 全部任务：答案翻转率(逐条 parsed_answer 串化比较) + Wilson 95% CI
  - 检验族(任务×臂)内 Holm 校正

用法：
  python make_iiu.py --model qwen3-vl-flash --arm S2-textonly
  python make_iiu.py --all            # 所有模型 × 所有已有臂记录
输出：derived/stats/iiu_<model>_<arm>.{json,md}，--all 时另出汇总 derived/stats/iiu_summary.md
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

MODELS = {  # 目录名 -> 论文名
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
    """parsed_answer 串化（列表/字典稳定串化）。"""
    return json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else str(v)


def wilson(k, n):
    if n == 0:
        return (None, None)
    lo, hi = st.wilson_ci(k, n)
    return (round(lo * 100, 1), round(hi * 100, 1))


def kl_div(pa: Counter, pb: Counter) -> float | None:
    """对称化 KL(Jensen-Shannon 距离的 KL 版)：对两个经验分布求平均分布上的对称 KL。"""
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
    """intact/arm 均为同一 task 的记录列表，按 pair_id<->id 配对。"""
    if arm_name == "S4-grid":
        # S4 是重格式化的九宫格定位任务（非同格式扰动），与完好臂的框答案不可比：
        # 只报网格准确率 + 单元格分布，不计算 IIU/翻转率
        ok = [r for r in arm if r.get("score") and "exact" in r["score"]]
        d = {"arm": arm_name, "n_paired": len(ok),
             "note": "S4 为重格式化任务（9 选 1 格），无同格式完好臂对照，不计算 IIU/翻转率"}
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

    # 翻转率（逐条答案比较；T2 比较框数与框集串化）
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

    if t in ("T1", "T4", "T5"):  # 二值正确率任务（T5 含 level 题：score.exact 同样存在）
        ki, ka = sum(exact(i) or 0 for i in iv), sum(exact(a) or 0 for a in av)
        ni = sum(1 for i in iv if exact(i) is not None)
        na_ = sum(1 for a in av if exact(a) is not None)
        pi, pa = ki / ni, ka / na_
        d.update({"p_intact": round(pi, 4), "p_arm": round(pa, 4),
                  "iiu": round(pi - pa, 4)})
        if pa < 1:
            d["iiu_norm"] = round((pi - pa) / (1 - pa), 4)
        # McNemar（配对二值，仅两臂都可判分的条目）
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
            # POR 差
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
    L.append("| task | n | 完好 | 臂 | IIU | 归一IIU | 翻转率[CI] | 附带 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for t, d in res["by_task"].items():
        extra = []
        if "grid_acc" in d:
            L.append(f"| {t} | {d['n_paired']} | — | 网格准确率 {d['grid_acc']} {d['grid_acc_ci']} | "
                     f"重格式化任务 | — | — | top 格: {d.get('cell_dist_top')} |")
            continue
        if "iiu" in d:
            extra.append(f"McNemar p={d['mcnemar']['p_value']}")
        if "qwk_arm" in d:
            extra.append(f"QWK {d['qwk_intact']}→{d['qwk_arm']}")
        if "setf1_arm" in d:
            extra.append(f"setF1 {d['setf1_intact']}→{d['setf1_arm']}; 塌缩 {d['collapse_intact'][1]}→{d['collapse_arm'][1]}")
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
        frs = f"{fr} {d['flip_ci']}" if fr is not None else "—（无可解析配对）"
        L.append(f"| {t} | {d['n_paired']} | {pi} | {pa} | {d.get('iiu', '')} | {d.get('iiu_norm', '')} | "
                 f"{frs} | {'; '.join(extra)} |")
    if "tests_holm" in res:
        L.append("")
        L.append("Holm 校正后检验：")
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
    ap.add_argument("--model", default=None, help="records/ 下的目录名（如 qwen3-vl-flash）")
    ap.add_argument("--arm", default=None, choices=ARMS)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.all:
        found = 0
        lines = ["# IIU 剖面汇总（全部模型 × 已有臂记录）", ""]
        for m in MODELS:
            for a in ARMS:
                r = run(m, a)
                if r is None:
                    continue
                found += 1
                (OUT / f"iiu_{m}_{a}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
                lines.append(fmt(r))
                lines.append("")
        lines.insert(1, f"共 {found} 个 模型×臂 组合。完好臂 = OrthoBench-VG-lite-base（既有记录，零新增调用）。")
        (OUT / "iiu_summary.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"完成 {found} 组 -> {OUT / 'iiu_summary.md'}")
        return
    if not args.model or not args.arm:
        sys.exit("需要 --model + --arm，或 --all")
    r = run(args.model, args.arm)
    if r is None:
        sys.exit("记录缺失：检查 records/<model>/records/ 下完好臂与该臂的 jsonl 是否存在")
    (OUT / f"iiu_{args.model}_{args.arm}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(fmt(r))


if __name__ == "__main__":
    main()
