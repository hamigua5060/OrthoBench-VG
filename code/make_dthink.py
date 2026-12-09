#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ΔThink 分析器：同一模型的思考 vs 非思考配对对比（思考轮数据落地后一键出结果）。

用法（思考轮跑完后）:
  python make_dthink.py --model deepseek-flash

输出: derived/stats/dthink_{model}.md / .json
  - 逐任务 Δ（exact/acc、MAE、F1）+ 配对 McNemar / Wilcoxon
  - 答案塌缩对比（思考是否加剧/缓解先验）
  - T5 先验率(POR)、T6 预测中位数对比（锚定移动）
  - reasoning_content 覆盖率与截断率
"""
import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
from stats_v3 import mcnemar_exact, wilcoxon_signed_rank  # noqa: E402

RUNS = paths.RUNS


def load(p):
    out = []
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:  # noqa: BLE001
                pass
    return out


def task_exact(rs):
    return {r["id"]: r["score"]["exact"] for r in rs if r.get("score") and "exact" in r["score"]}


def task_err(rs):
    return {r["id"]: r["score"]["abs_err"] for r in rs if r.get("score") and "abs_err" in r["score"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-flash")
    args = ap.parse_args()
    d = RUNS / args.model / "records"
    base = [r for r in load(d / "OrthoBench-VG-lite-base.jsonl") if not r.get("error")]
    think_p = d / "OrthoBench-VG-lite-thinking.jsonl"
    if not think_p.exists():
        sys.exit(f"思考轮记录不存在: {think_p}")
    think = [r for r in load(think_p) if not r.get("error")]

    res = {"model": args.model, "n_base": len(base), "n_think": len(think)}
    L = [f"# ΔThink: {args.model}（lite 全量配对）", "",
         f"非思考 n={len(base)} | 思考 n={len(think)} | "
         f"思考轮 reasoning 留存 {sum(1 for r in think if r.get('reasoning_content'))} 条 | "
         f"截断率 思考 {sum(1 for r in think if r.get('finish_reason')=='length')/max(1,len(think)):.1%} / "
         f"非思考 {sum(1 for r in base if r.get('finish_reason')=='length')/max(1,len(base)):.1%}", "",
         "| 任务 | 指标 | 非思考 | 思考 | Δ | 检验 |", "|---|---|---|---|---|---|"]

    for t in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        bt = [r for r in base if r["task"] == t]
        kt = [r for r in think if r["task"] == t]
        if not bt or not kt:
            continue
        # exact 类
        if t in ("T1", "T4"):
            eb, ek = task_exact(bt), task_exact(kt)
            ids = sorted(set(eb) & set(ek))
            if ids:
                va, vb = [eb[i] for i in ids], [ek[i] for i in ids]
                mc = mcnemar_exact(sum(1 for x, y in zip(va, vb) if x > y), sum(1 for x, y in zip(va, vb) if x < y))
                L.append(f"| {t} | acc | {sum(va)/len(va):.3f} | {sum(vb)/len(vb):.3f} | "
                         f"{(sum(vb)-sum(va))/len(ids):+.3f} | McNemar p={mc['p_value']:.3g} |")
        # F1 类
        if t in ("T2", "T3"):
            fb = {r["id"]: r["score"].get("f1") for r in bt if r.get("score") and r["score"].get("f1") is not None}
            fk = {r["id"]: r["score"].get("f1") for r in kt if r.get("score") and r["score"].get("f1") is not None}
            ids = sorted(set(fb) & set(fk))
            if ids:
                mb = sum(fb[i] for i in ids) / len(ids)
                mk = sum(fk[i] for i in ids) / len(ids)
                w = wilcoxon_signed_rank([fb[i] for i in ids], [fk[i] for i in ids])
                L.append(f"| {t} | 集合F1(均值) | {mb:.3f} | {mk:.3f} | {mk-mb:+.3f} | Wilcoxon p={w['p_value']:.3g} |")
        # MAE 类
        if t in ("T4", "T5", "T6"):
            eb, ek = task_err(bt), task_err(kt)
            ids = sorted(set(eb) & set(ek))
            if ids:
                mb = sum(eb[i] for i in ids) / len(ids)
                mk = sum(ek[i] for i in ids) / len(ids)
                w = wilcoxon_signed_rank([eb[i] for i in ids], [ek[i] for i in ids])
                name = {"T4": "MAE(级)", "T5": "计数MAE", "T6": "MAE(月)"}[t]
                L.append(f"| {t} | {name} | {mb:.2f} | {mk:.2f} | {mk-mb:+.2f} | Wilcoxon p={w['p_value']:.3g} |")
        # T5 层级 exact
        if t == "T5":
            lb = {r["id"]: r["score"]["exact"] for r in bt if r.get("score") and r["answer_type"] != "integer"}
            lk = {r["id"]: r["score"]["exact"] for r in kt if r.get("score") and r["answer_type"] != "integer"}
            ids = sorted(set(lb) & set(lk))
            if ids:
                ab, ak = sum(lb[i] for i in ids) / len(ids), sum(lk[i] for i in ids) / len(ids)
                mc = mcnemar_exact(sum(1 for i in ids if lb[i] > lk[i]), sum(1 for i in ids if lb[i] < lk[i]))
                L.append(f"| T5 | 层级acc | {ab:.3f} | {ak:.3f} | {ak-ab:+.3f} | McNemar p={mc['p_value']:.3g} |")

    # 塌缩与锚定对比
    L += ["", "## 先验行为对比（思考 vs 非思考）", ""]
    for tag, rs in (("非思考", base), ("思考", think)):
        t5 = [r for r in rs if r["task"] == "T5" and r["answer_type"] == "integer"
              and isinstance(r.get("parsed_answer"), int) and int(r["gt_answer"]) <= 20]
        t6 = [r for r in rs if r["task"] == "T6" and r.get("parsed_answer") is not None]
        g6 = [float(r["gt_answer"]) for r in t6]
        mu = sum(g6) / len(g6) if g6 else 0
        t1 = [r for r in rs if r["task"] == "T1" and r.get("parsed_answer") is not None]
        ab_share = sum(1 for r in t1 if r["parsed_answer"] == "abnormal") / max(1, len(t1))
        L.append(f"- {tag}: T5先验率(测≥23|GT≤20) "
                 f"{sum(1 for r in t5 if r['parsed_answer'] >= 23)/max(1,len(t5)):.1%} | "
                 f"T6预测中位 {statistics.median([float(r['parsed_answer']) for r in t6]) if t6 else '-'} (GT均 {mu:.0f}) | "
                 f"T1报abnormal率 {ab_share:.0%}")
    out = paths.STATS
    out.mkdir(exist_ok=True)
    (out / f"dthink_{args.model}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"dthink_{args.model}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n-> derived/stats/dthink_{args.model}.md")


if __name__ == "__main__":
    main()
