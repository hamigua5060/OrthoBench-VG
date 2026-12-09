#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 统计检验工具（实验计划 v3 §3.2）。纯标准库实现。

检验族:
  wilson      Wilson score CI（比例的区间估计）
  binom       精确二项检验（单侧/双侧, vs 基线或随机线）
  mcnemar     McNemar 精确检验（配对正确性, 二项特例）
  bootstrap   配对 bootstrap（任意指标的差值 CI: exact/abs_err/f1/mae/letter）
  qwk         二次加权 Kappa + bootstrap CI
  wilcoxon    配对 Wilcoxon signed-rank（正态近似, 含打结校正）
  compare     一键对比两个 run（acc+Wilson+McNemar, 连续量自动 Wilcoxon/bootstrap）
  osr         S1 遮挡对比（lesion vs random 的框级匹配丢失率, 两比例检验）

用法示例:
  python stats_v3.py compare --run-a records/<column>/records/S0-main-base.jsonl \
                             --run-b records/<column>/records/S0-main-thinking.jsonl
  python stats_v3.py wilson --k 144 --n 200
  python stats_v3.py binom --k 9 --n 50 --p0 0.25
  python stats_v3.py osr --lesion records/<column>/records/S1-occlude-lesion-thinking.jsonl \
                         --random records/<column>/records/S1-occlude-random-thinking.jsonl \
                         --s0 records/<column>/records/S0-main-thinking.jsonl
  python stats_v3.py selftest
"""
import argparse
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
import paths
OUT = paths.STATS
Z95 = 1.959963984540054


# ---------------------------------------------------------------- 基础分布

def binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(binom_pmf(i, n, p) for i in range(0, k + 1))


# ---------------------------------------------------------------- 检验实现

def wilson_ci(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score 区间。返回 (lo, hi)。"""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def binom_test(k: int, n: int, p0: float = 0.5, alternative: str = "greater") -> dict:
    """精确二项检验。greater: 观察成功率 > p0。"""
    if alternative == "greater":
        p = sum(binom_pmf(i, n, p0) for i in range(k, n + 1))
    elif alternative == "less":
        p = binom_cdf(k, n, p0)
    else:  # two-sided: 按 Newcombe/Wilson 建议取 2*单侧并截 1
        tail = sum(binom_pmf(i, n, p0) for i in range(k, n + 1))
        p = min(1.0, 2 * min(tail, 1 - tail + binom_pmf(k, n, p0)))
    return {"k": k, "n": n, "p0": p0, "alternative": alternative,
            "p_value": round(p, 6), "ci95_wilson": tuple(round(x, 4) for x in wilson_ci(k, n))}


def mcnemar_exact(b: int, c: int) -> dict:
    """b=仅A对, c=仅B对 的不一致对数。精确二项(0.5)双侧。"""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    tail = min(binom_cdf(min(b, c), n, 0.5), 1 - binom_cdf(max(b, c) - 1, n, 0.5))
    return {"b_only_a_correct": b, "c_only_b_correct": c, "discordant": n,
            "p_value": round(min(1.0, 2 * tail), 6)}


def paired_bootstrap(vals_a: list, vals_b: list, n_boot: int = 10000, seed: int = 42,
                     agg=None) -> dict:
    """配对 bootstrap：差值 agg(a)-agg(b) 的 95% CI（百分位法）。"""
    assert len(vals_a) == len(vals_b) and vals_a
    agg = agg or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(agg([vals_a[i] for i in idx]) - agg([vals_b[i] for i in idx]))
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]
    point = agg(vals_a) - agg(vals_b)
    return {"n": n, "n_boot": n_boot, "diff": round(point, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "ci_excludes_zero": not (lo <= 0 <= hi)}


def quadratic_weighted_kappa(pairs: list) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    labels = sorted({v for p in pairs for v in p})
    idx = {v: i for i, v in enumerate(labels)}
    k = len(labels)
    obs = [[0] * k for _ in range(k)]
    for g, p in pairs:
        obs[idx[g]][idx[p]] += 1
    gt_hist = [sum(obs[i]) for i in range(k)]
    pr_hist = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((labels[i] - labels[j]) / max(k - 1, 1)) ** 2
            num += w * obs[i][j] / n
            den += w * gt_hist[i] * pr_hist[j] / (n * n)
    return None if den == 0 else 1 - num / den


def qwk_bootstrap(pairs: list, n_boot: int = 10000, seed: int = 42) -> dict:
    point = quadratic_weighted_kappa(pairs)
    rng = random.Random(seed)
    n = len(pairs)
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        s = quadratic_weighted_kappa([pairs[i] for i in idx])
        if s is not None:
            stats.append(s)
    stats.sort()
    return {"n": n, "qwk": round(point, 4) if point is not None else None,
            "ci95": [round(stats[int(0.025 * len(stats))], 4), round(stats[int(0.975 * len(stats)) - 1], 4)]}


def wilcoxon_signed_rank(vals_a: list, vals_b: list) -> dict:
    """配对 Wilcoxon signed-rank（正态近似, 含打结/零差校正）。检验中位差=0。"""
    d = [a - b for a, b in zip(vals_a, vals_b)]
    d = [x for x in d if x != 0]
    n = len(d)
    if n < 1:
        return {"n_nonzero": n, "p_value": 1.0}
    ranked = sorted((abs(x), i) for i, x in enumerate(d))
    # 平均秩（处理并列 |d|）
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for kk in range(i, j + 1):
            ranks[ranked[kk][1]] = avg
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    tie_groups = Counter(ranks)
    sigma_sq = n * (n + 1) * (2 * n + 1) / 24 - sum(t * (t * t - 1) for t in tie_groups.values()) / 48
    sigma = math.sqrt(max(sigma_sq, 1e-12))
    z = (w_plus - mu) / sigma
    p = 2 * (1 - NormalDist().cdf(abs(z)))
    return {"n_nonzero": n, "w_plus": w_plus, "z": round(z, 4), "p_value": round(p, 6)}


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """两比例 z 检验（双侧）。"""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) or 1e-12
    z = (p1 - p2) / se
    return {"p1": round(p1, 4), "p2": round(p2, 4), "diff": round(p1 - p2, 4),
            "z": round(z, 4), "p_value": round(2 * (1 - NormalDist().cdf(abs(z))), 6),
            "ci95_diff": [round(p1 - p2 - Z95 * se, 4), round(p1 - p2 + Z95 * se, 4)]}


# ---------------------------------------------------------------- 记录读取与指标提取

def load_jsonl(p: Path) -> list:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def per_item_metric(records: list, metric: str) -> dict:
    """从记录抽取逐条指标，按 id（或 pair_id）返回 {id: float}。"""
    out = {}
    for r in records:
        sc = r.get("score")
        if sc is None:
            continue
        key = r.get("pair_id") or r["id"]
        if metric == "exact":
            if "exact" in sc:
                v = sc["exact"]
            elif "exact_set" in sc:
                v = sc["exact_set"]
            elif "mcq_letter_correct" in r:
                v = r["mcq_letter_correct"]
            else:
                continue
        elif metric in ("abs_err", "mae"):
            v = sc.get("abs_err")
            if v is None:
                continue
        elif metric == "f1":
            v = sc.get("f1")
            if v is None:
                continue
        else:
            raise SystemExit(f"未知指标: {metric}")
        out[key] = float(v)
    return out


def extract_pairs(a: dict, b: dict):
    keys = sorted(set(a) & set(b))
    return keys, [a[k] for k in keys], [b[k] for k in keys]


def collapse_rate(records: list) -> dict:
    """答案塌缩率（最高频答案占比），按任务分组。"""
    by_task = {}
    for r in records:
        v = r.get("parsed_answer")
        if v is None:
            continue
        by_task.setdefault(r["task"], []).append(json.dumps(v, ensure_ascii=False))
    return {t: round(Counter(vs).most_common(1)[0][1] / len(vs), 4) for t, vs in sorted(by_task.items())}


# ---------------------------------------------------------------- 子命令

def cmd_selftest() -> int:
    ok = True

    def check(name, got, exp, tol=1e-6):
        nonlocal ok
        good = abs(got - exp) <= tol if isinstance(exp, float) else got == exp
        ok &= good
        print(f"  {'✓' if good else '✗'} {name}: got={got} expect={exp}")

    print("wilson_ci(144,200):")
    lo, hi = wilson_ci(144, 200)
    check("lo", round(lo, 4), 0.6541, 5e-4)  # 手算复核: p̂=.72, z=1.96
    check("hi", round(hi, 4), 0.7776, 5e-4)

    print("binom_test(9,50,0.25):")
    r = binom_test(9, 50, 0.25, "greater")
    check("p", r["p_value"], round(sum(binom_pmf(i, 50, 0.25) for i in range(9, 51)), 6), 1e-9)
    r2 = binom_test(9, 50, 0.25, "less")
    check("less 侧 ≈ 0.164 (v2 §1.1 的 T2 复算值)", round(r2["p_value"], 3), 0.164, 1e-3)

    print("binom_test(16,25,0.5) vs 6/25 (McNemar 一致性):")
    check("m=binom(16,25,.5)", mcnemar_exact(16, 9)["p_value"],
          round(2 * min(binom_cdf(9, 25, 0.5), 1 - binom_cdf(15, 25, 0.5)), 6), 1e-9)

    print("mcnemar_exact(10,2) 应显著:")
    r = mcnemar_exact(10, 2)
    print("  ", r)
    ok &= r["p_value"] < 0.05

    print("two_proportion_test(30,100,20,100):")
    r = two_proportion_test(30, 100, 20, 100)
    print("  ", r)
    check("z", r["z"], round((0.3 - 0.2) / math.sqrt(0.25 * 0.75 * 0.02), 4), 1e-3)

    print("wilcoxon([6,3,1,-2,-4],[0]*5) 手算例:")
    r = wilcoxon_signed_rank([6, 3, 1, -2, -4], [0, 0, 0, 0, 0])
    print("  ", r)  # |d|=1,2,3,4,6 → 秩 1..5; 正差 6,3,1 → 秩 5+3+1 = 9
    check("w_plus", r["w_plus"], 9.0)

    print("qwk 完全一致=1, 完全反序=-1:")
    check("一致", round(quadratic_weighted_kappa([(0, 0), (1, 1), (2, 2)]), 6), 1.0)
    check("反序", round(quadratic_weighted_kappa([(0, 2), (1, 1), (2, 0)]), 6), -1.0)

    print("paired_bootstrap 平移 1.0 的 CI 不含 0:")
    r = paired_bootstrap([x + 1 for x in range(50)], list(range(50)))
    ok &= r["ci_excludes_zero"]
    print("  ", r)

    print("\nselftest:", "全部通过 ✓" if ok else "存在失败 ✗")
    return 0 if ok else 1


def cmd_compare(args):
    ra, rb = load_jsonl(Path(args.run_a)), load_jsonl(Path(args.run_b))
    if getattr(args, "task", None):
        ra = [r for r in ra if r["task"] == args.task]
        rb = [r for r in rb if r["task"] == args.task]
    metric = args.metric
    da, db = per_item_metric(ra, metric), per_item_metric(rb, metric)
    keys, va, vb = extract_pairs(da, db)
    out = {"run_a": args.run_a, "run_b": args.run_b, "metric": metric, "n_paired": len(keys)}
    if metric == "exact":
        ka, kb = sum(va), sum(vb)
        out["acc_a"] = round(ka / len(va), 4) if va else None
        out["acc_b"] = round(kb / len(vb), 4) if vb else None
        out["ci95_a"] = tuple(round(x, 4) for x in wilson_ci(int(ka), len(va)))
        out["ci95_b"] = tuple(round(x, 4) for x in wilson_ci(int(kb), len(vb)))
        out["mcnemar"] = mcnemar_exact(int(sum(1 for x, y in zip(va, vb) if x > y)),
                                       int(sum(1 for x, y in zip(va, vb) if x < y)))
        out["delta"] = round(out["acc_a"] - out["acc_b"], 4)
    else:
        out["mean_a"] = round(sum(va) / len(va), 4)
        out["mean_b"] = round(sum(vb) / len(vb), 4)
        out["wilcoxon"] = wilcoxon_signed_rank(va, vb)
        out["bootstrap_diff"] = paired_bootstrap(va, vb)
    out["collapse_a"] = collapse_rate(ra)
    out["collapse_b"] = collapse_rate(rb)
    return out


def cmd_osr(args):
    """S1 遮挡: lesion vs random 的框级匹配丢失率。以 S0 已匹配框(IoU≥thr)为分析单位。"""
    s0 = {r.get("pair_id") or r["id"]: r for r in load_jsonl(Path(args.s0))}
    thr = args.iou_thr
    rows = {"lesion": [0, 0], "random": [0, 0]}  # [丢失, 存续]
    for name, path in (("lesion", args.lesion), ("random", args.random)):
        if not path:
            continue
        for r in load_jsonl(Path(path)):
            base = s0.get(r.get("pair_id") or r["id"])
            if not base or not base.get("score") or not r.get("score"):
                continue
            s0_ious = base["score"].get("matched_ious", [])
            s1_ious = r["score"].get("matched_ious", [])
            for v in s0_ious:
                if v >= thr:  # S0 中以 ≥thr 匹配的框
                    rows[name][0 if v not in s1_ious else 1] += 1
    (l_lost, l_kept), (r_lost, r_kept) = rows["lesion"], rows["random"]
    out = {"iou_threshold": thr,
           "lesion": {"lost": l_lost, "kept": l_kept, "rate": round(l_lost / (l_lost + l_kept), 4) if l_lost + l_kept else None},
           "random": {"lost": r_lost, "kept": r_kept, "rate": round(r_lost / (r_lost + r_kept), 4) if r_lost + r_kept else None}}
    if l_lost + l_kept and r_lost + r_kept:
        out["osr"] = round(out["lesion"]["rate"] - out["random"]["rate"], 4)
        out["two_proportion"] = two_proportion_test(l_lost, l_lost + l_kept, r_lost, r_lost + r_kept)
    return out


def save(result: dict, name: str):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"-> {p}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p = sub.add_parser("wilson"); p.add_argument("--k", type=int, required=True); p.add_argument("--n", type=int, required=True)
    p = sub.add_parser("binom"); p.add_argument("--k", type=int, required=True); p.add_argument("--n", type=int, required=True)
    p.add_argument("--p0", type=float, default=0.5); p.add_argument("--alternative", default="greater", choices=["greater", "less", "two-sided"])

    p = sub.add_parser("compare")
    p.add_argument("--run-a", required=True); p.add_argument("--run-b", required=True)
    p.add_argument("--metric", default="exact", choices=["exact", "abs_err", "f1"])
    p.add_argument("--task", default=None, help="只比较指定任务(如 T4)")

    p = sub.add_parser("bootstrap")
    p.add_argument("--run-a", required=True); p.add_argument("--run-b", required=True)
    p.add_argument("--metric", default="abs_err", choices=["abs_err", "f1"])
    p.add_argument("--n-boot", type=int, default=10000)

    p = sub.add_parser("qwk"); p.add_argument("--run", required=True)
    p = sub.add_parser("wilcoxon"); p.add_argument("--run-a", required=True); p.add_argument("--run-b", required=True)
    p.add_argument("--metric", default="abs_err", choices=["abs_err", "f1"])

    p = sub.add_parser("osr")
    p.add_argument("--lesion", required=True); p.add_argument("--random", required=True)
    p.add_argument("--s0", required=True); p.add_argument("--iou-thr", type=float, default=0.3)

    args = ap.parse_args()
    if args.cmd == "selftest":
        sys.exit(cmd_selftest())
    if args.cmd == "wilson":
        save({"k": args.k, "n": args.n, "ci95": tuple(round(x, 4) for x in wilson_ci(args.k, args.n))}, "wilson")
    elif args.cmd == "binom":
        save(binom_test(args.k, args.n, args.p0, args.alternative), "binom")
    elif args.cmd == "compare":
        save(cmd_compare(args), "compare")
    elif args.cmd == "bootstrap":
        da, db = per_item_metric(load_jsonl(Path(args.run_a)), args.metric), per_item_metric(load_jsonl(Path(args.run_b)), args.metric)
        _, va, vb = extract_pairs(da, db)
        save(paired_bootstrap(va, vb, args.n_boot), "bootstrap")
    elif args.cmd == "qwk":
        recs = [r for r in load_jsonl(Path(args.run)) if r.get("task") == "T4" and r.get("parsed_answer") is not None and isinstance(r["parsed_answer"], int)]
        save(qwk_bootstrap([(int(r["gt_answer"]), r["parsed_answer"]) for r in recs]), "qwk")
    elif args.cmd == "wilcoxon":
        da, db = per_item_metric(load_jsonl(Path(args.run_a)), args.metric), per_item_metric(load_jsonl(Path(args.run_b)), args.metric)
        _, va, vb = extract_pairs(da, db)
        save(wilcoxon_signed_rank(va, vb), "wilcoxon")
    elif args.cmd == "osr":
        save(cmd_osr(args), "osr")


if __name__ == "__main__":
    main()
