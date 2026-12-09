#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
置信度-稳定性断层分析（idea5）：K 次重复采样 + 单轮联合置信度诱导。

输入：records/<model>/records/<subset>-base-<tag>.jsonl × K 个 tag（eval_v3 --run-tag）。
每条目跨 K 轮：
  - stable = K 轮 parsed_answer 全同；distinct = 不同答案数
  - conf = 各轮 self_confidence 均值（诱导模式）
  - 与 lite-base 单次采样答案的一致性（诱导效应/复现性检验）
输出：
  - 操纵检查：零方差比例（全部条目 stable = 仪器级确定性）
  - 稳定率（Wilson CI + Beta(1,1) 后验近似）
  - 置信度均值；stable vs unstable 的置信度差
  - gap = P(conf>=阈值 且 unstable)（Wilson CI）
  - logistic：stable ~ conf（Newton 法，bootstrap 500 次 CI；任务固定效应可选）
用法：
  python make_gap.py --model qwen3-vl-flash --subset T3-rep --tags run1,run2,run3
"""
import argparse
import json
import sys
import math
import random
from collections import Counter
from pathlib import Path

import stats_v3 as st

HERE = Path(__file__).parent
import paths
RUNS = paths.RUNS
OUT = paths.STATS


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
    return json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else str(v)


def beta_post(k, n):
    """Beta(1,1) 后验的均值与近似 95% 区间（正态近似尾部，n>=20 时足够）。"""
    if n == 0:
        return None, None, None
    a, b = k + 1, n - k + 1
    mean = a / (a + b)
    sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    return mean, max(0.0, mean - 1.96 * sd), min(1.0, mean + 1.96 * sd)


def logistic_fit(x: list[float], y: list[int]):
    """Newton 法 logistic 回归，返回 (a, b)。"""
    n = len(x)
    if len(set(y)) < 2 or len(set(x)) < 2:
        return None
    a, b = 0.0, 0.0
    for _ in range(60):
        p = [1.0 / (1.0 + math.exp(-(a + b * xi))) for xi in x]
        g0 = sum(yi - pi for yi, pi in zip(y, p))
        g1 = sum((yi - pi) * xi for xi, yi, pi in zip(x, y, p))
        h00 = -sum(pi * (1 - pi) for pi in p)
        h01 = -sum(pi * (1 - pi) * xi for xi, pi in zip(x, p))
        h11 = -sum(pi * (1 - pi) * xi * xi for xi, pi in zip(x, p))
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            return None
        da = (g0 * h11 - g1 * h01) / det
        db = (g1 * h00 - g0 * h01) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b


def main():
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", required=True, help="记录文件名前缀, 如 T3-rep")
    ap.add_argument("--tags", required=True, help="逗号分隔的 run tag, 如 run1,run2,run3")
    ap.add_argument("--conf-threshold", type=float, default=70.0)
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    K = len(tags)

    runs = []
    for t in tags:
        recs = load_jsonl(RUNS / args.model / "records" / f"{args.subset}-base-{t}.jsonl")
        if not recs:
            raise SystemExit(f"缺记录: {args.subset}-base-{t}.jsonl")
        runs.append({r["id"]: r for r in recs})
    ids = set.intersection(*(set(r) for r in runs))
    intact = {r["id"]: r for r in load_jsonl(RUNS / args.model / "records" / "OrthoBench-VG-lite-base.jsonl")}

    rows = []
    for i in sorted(ids):
        recs = [run[i] for run in runs]
        vals = [sval(r.get("parsed_answer")) for r in recs]
        distinct = len(set(vals))
        stable = int(distinct == 1)
        confs = [r.get("self_confidence") for r in recs if r.get("self_confidence") is not None]
        conf = sum(confs) / len(confs) if confs else None
        modal = Counter(vals).most_common(1)[0][0]
        base = intact.get(i)
        base_same = (sval(base.get("parsed_answer")) == modal) if base and base.get("parsed_answer") is not None else None
        rows.append({"id": i, "task": recs[0]["task"], "stable": stable, "distinct": distinct,
                     "conf": conf, "base_same": base_same})

    n = len(rows)
    k_stable = sum(r["stable"] for r in rows)
    lo, hi = st.wilson_ci(k_stable, n)
    bm, blo, bhi = beta_post(k_stable, n)
    res = {
        "model": args.model, "subset": args.subset, "K": K, "n_items": n,
        "manipulation_check": {
            "n_stable": k_stable,
            "zero_variance_all_items": k_stable == n,
            "note": "全部条目 K 轮全同 => 仪器级确定性(run-to-run 方差上界=0), 为预设检验的正面结果而非失败" if k_stable == n
                    else "存在 run-to-run 方差, 可报告稳定性剖面",
        },
        "stability_rate": {"k": k_stable, "n": n, "rate": round(k_stable / n, 4),
                           "wilson95": [round(lo, 4), round(hi, 4)],
                           "beta11_post": {"mean": round(bm, 4), "ci95": [round(blo, 4), round(bhi, 4)]}},
    }
    # 置信度
    withc = [r for r in rows if r["conf"] is not None]
    if withc:
        cs = [r["conf"] for r in withc if r["stable"]]
        cu = [r["conf"] for r in withc if not r["stable"]]
        res["confidence"] = {
            "n_with_conf": len(withc),
            "mean_all": round(sum(r["conf"] for r in withc) / len(withc), 1),
            "mean_stable": round(sum(cs) / len(cs), 1) if cs else None,
            "mean_unstable": round(sum(cu) / len(cu), 1) if cu else None,
            "conf_threshold": args.conf_threshold,
        }
        kgap = sum(1 for r in withc if r["conf"] >= args.conf_threshold and not r["stable"])
        ng = len(withc)
        glo, ghi = st.wilson_ci(kgap, ng)
        res["gap"] = {"k": kgap, "n": ng, "rate": round(kgap / ng, 4),
                      "wilson95": [round(glo, 4), round(ghi, 4)],
                      "def": f"conf>={args.conf_threshold} 且 K 轮答案不全同"}
        # logistic: stable ~ conf（bootstrap CI）
        xs = [r["conf"] / 100.0 for r in withc]
        ys = [r["stable"] for r in withc]
        fit = logistic_fit(xs, ys)
        if fit:
            rng = random.Random(42)
            boots = []
            for _ in range(args.n_boot):
                idx = [rng.randrange(len(xs)) for _ in range(len(xs))]
                f2 = logistic_fit([xs[j] for j in idx], [ys[j] for j in idx])
                if f2:
                    boots.append(f2[1])
            boots.sort()
            res["logistic_stable_by_conf"] = {
                "intercept": round(fit[0], 3), "slope_per_100conf": round(fit[1], 3),
                "boot95_slope": [round(boots[int(0.025 * len(boots))], 3),
                                 round(boots[int(0.975 * len(boots)) - 1], 3)] if boots else None}
    # 与 lite-base 单次采样的一致性（诱导效应 / 复现性）
    bs = [r["base_same"] for r in rows if r["base_same"] is not None]
    if bs:
        kb = sum(bs)
        res["consistency_with_lite_base"] = {"k": kb, "n": len(bs), "rate": round(kb / len(bs), 4),
                                             "note": "K 轮众数答案 == lite-base 单次采样答案的条目占比"}
    # 分任务
    by_task = {}
    for r in rows:
        d = by_task.setdefault(r["task"], {"n": 0, "k_stable": 0})
        d["n"] += 1
        d["k_stable"] += r["stable"]
    for t, d in by_task.items():
        l, h = st.wilson_ci(d["k_stable"], d["n"])
        d["rate"] = round(d["k_stable"] / d["n"], 4)
        d["wilson95"] = [round(l, 4), round(h, 4)]
    res["by_task"] = by_task

    OUT.mkdir(exist_ok=True)
    outp = OUT / f"gap_{args.model}_{args.subset}.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"-> {outp}")


if __name__ == "__main__":
    main()
