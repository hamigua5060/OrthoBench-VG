#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行中审计器（制度化"早发现"）：任何一轮评测跑完一批后立即调用，输出
  1) 完成度与错误/解析失败率
  2) 各任务答案多样性（唯一答案数 / top 答案占比 = 塌缩预警）
  3) token 与费用外推（按厂商价格表）
  4) 可选: 与另一模式记录按 pair_id 对齐的早期 Δ 读数
用法:
  python audit_run.py --run records/deepseek-flash/records/OrthoBench-VG-lite-thinking.jsonl \
                      [--vendor deepseek] [--mode thinking] [--compare ../OrthoBench-VG-lite-base.jsonl]
退出码 2 = 触发预警（塌缩/解析率/费用外推超阈），供批处理脚本阻断后续批次。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PRICE = {  # 元/百万token: (输入, 输出); deepseek 区分时段由调用方传入倍率
    "dashscope": (0.15, 1.5), "zhipu": (1.0, 3.0), "qianfan": (3.0, 9.0),
    "deepseek": (1.0, 4.0), "ling": (0.0, 0.0), "kimi": (20.0, 100.0),
}
WARN = {"parse_fail": 0.05, "collapse_share": 0.90, "cost_project": None}  # cost_project 由调用方注入


def load(p):
    out = []
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:  # noqa: BLE001
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--vendor", default=None)
    ap.add_argument("--mode", default="base")
    ap.add_argument("--compare", default=None, help="另一模式记录(如非思考), 输出早期Δ")
    ap.add_argument("--total", type=int, default=4631)
    ap.add_argument("--cost-cap", type=float, default=None, help="费用外推上限(元), 超限预警")
    ap.add_argument("--no-collapse-warn", action="store_true", help="MCQ 等协议下答案本就受限时关闭塌缩预警")
    args = ap.parse_args()

    recs = load(args.run)
    ok = [r for r in recs if not r.get("error")]
    n = len(ok)
    warns = []
    if n == 0:
        print("no records yet")
        sys.exit(0)

    print(f"== 审计 {args.run}")
    print(f"成功 {n}/{args.total} ({n/args.total:.0%}) | API错误 {len(recs)-n} | 解析失败 {sum(1 for r in ok if not r.get('parse_ok'))}")
    pf = sum(1 for r in ok if not r.get("parse_ok")) / n
    if pf > WARN["parse_fail"]:
        warns.append(f"解析失败率 {pf:.1%} > {WARN['parse_fail']:.0%}")

    # 答案多样性 / 塌缩预警（逐任务）
    for t in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        rs = [r for r in ok if r["task"] == t and r.get("parsed_answer") is not None]
        if len(rs) < 30:
            continue
        vals = [json.dumps(r["parsed_answer"], ensure_ascii=False, sort_keys=True) for r in rs]
        uniq = len(set(vals))
        top, cnt = Counter(vals).most_common(1)[0]
        share = cnt / len(rs)
        flag = ""
        if (not args.no_collapse_warn) and share > WARN["collapse_share"]:
            flag = " ⚠️塌缩"
            warns.append(f"{t} top答案占比 {share:.0%}（{top[:40]}）")
        print(f"  {t}: n={len(rs)} 唯一答案={uniq} top占比={share:.0%}{flag}")

    # token / 费用外推
    tin = sum(r.get("usage_prompt_tokens") or 0 for r in ok)
    tout = sum(r.get("usage_completion_tokens") or 0 for r in ok)
    if args.vendor:
        pin, pout = PRICE.get(args.vendor, (None, None))
        if pin is not None:
            proj = (tin / n * args.total * pin + tout / n * args.total * pout) / 1e6
            print(f"  token均: 入 {tin/n:.0f} / 出 {tout/n:.0f} -> 全量费用外推 ≈ ¥{proj:.1f}")
            if args.cost_cap and proj > args.cost_cap:
                warns.append(f"费用外推 ¥{proj:.1f} > 上限 ¥{args.cost_cap}")

    # 截断率
    tr = sum(1 for r in ok if r.get("finish_reason") == "length") / n
    if tr > 0.10:
        warns.append(f"截断率 {tr:.1%} > 10%")
    if tr:
        print(f"  截断率 {tr:.1%}")

    # 早期 Δ（与另一模式按 pair_id 对齐, exact 类指标）
    if args.compare:
        other = {r["id"]: r for r in load(args.compare) if not r.get("error") and r.get("score")}
        from collections import defaultdict
        agg = defaultdict(lambda: [0, 0, 0])  # task: [n共同, exact本, exact彼]
        for r in ok:
            o = other.get(r.get("pair_id") or r["id"].split("__")[0])
            if o is None or r.get("score") is None:
                continue
            key = "exact" if "exact" in r["score"] else ("exact_set" if "exact_set" in r["score"] else None)
            if key is None:
                continue
            a = agg[r["task"]]
            a[0] += 1
            a[1] += r["score"][key]
            a[2] += o["score"].get(key, o["score"].get("exact_set", 0))
        print("  早期Δ(本 vs 彼, 共同条目 exact):")
        for t, (m, a, b) in sorted(agg.items()):
            if m >= 20:
                print(f"    {t}: n={m} 本 {a/m:.1%} vs 彼 {b/m:.1%} (Δ{(a-b)/m:+.1%})")

    if warns:
        print("!! 预警:")
        for w in warns:
            print("   -", w)
        sys.exit(2)
    print("审计通过 ✓")


if __name__ == "__main__":
    main()
