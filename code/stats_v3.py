#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 statistical tests, standard library only.

Tests:
  wilson      Wilson score CI (interval for a proportion)
  binom       exact binomial test (one- or two-sided, vs a baseline or chance)
  mcnemar     exact McNemar test (paired correctness, a binomial special case)
  bootstrap   paired bootstrap (CI of the difference for any metric: exact/abs_err/f1/mae/letter)
  qwk         quadratic weighted kappa + bootstrap CI
  wilcoxon    paired Wilcoxon signed-rank (normal approximation with tie correction)
  compare     compare two runs (acc + Wilson + McNemar; Wilcoxon / bootstrap for continuous metrics)
  osr         S1 occlusion comparison (box-level match loss, lesion vs random, two-proportion test)

Examples:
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


# ---------------------------------------------------------------- basic distributions

def binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(binom_pmf(i, n, p) for i in range(0, k + 1))


# ---------------------------------------------------------------- tests

def wilson_ci(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval. Returns (lo, hi)."""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def binom_test(k: int, n: int, p0: float = 0.5, alternative: str = "greater") -> dict:
    """Exact binomial test. greater: observed success rate > p0."""
    if alternative == "greater":
        p = sum(binom_pmf(i, n, p0) for i in range(k, n + 1))
    elif alternative == "less":
        p = binom_cdf(k, n, p0)
    else:  # two-sided: 2 × one-sided, capped at 1, as recommended by Newcombe/Wilson
        tail = sum(binom_pmf(i, n, p0) for i in range(k, n + 1))
        p = min(1.0, 2 * min(tail, 1 - tail + binom_pmf(k, n, p0)))
    return {"k": k, "n": n, "p0": p0, "alternative": alternative,
            "p_value": round(p, 6), "ci95_wilson": tuple(round(x, 4) for x in wilson_ci(k, n))}


def mcnemar_exact(b: int, c: int) -> dict:
    """b = only A correct, c = only B correct (discordant pairs). Exact two-sided binomial (0.5)."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    tail = min(binom_cdf(min(b, c), n, 0.5), 1 - binom_cdf(max(b, c) - 1, n, 0.5))
    return {"b_only_a_correct": b, "c_only_b_correct": c, "discordant": n,
            "p_value": round(min(1.0, 2 * tail), 6)}


def paired_bootstrap(vals_a: list, vals_b: list, n_boot: int = 10000, seed: int = 42,
                     agg=None) -> dict:
    """Paired bootstrap: 95% CI of agg(a)-agg(b) (percentile method)."""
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
    """Paired Wilcoxon signed-rank (normal approximation with tie / zero-difference correction). Tests median difference = 0."""
    d = [a - b for a, b in zip(vals_a, vals_b)]
    d = [x for x in d if x != 0]
    n = len(d)
    if n < 1:
        return {"n_nonzero": n, "p_value": 1.0}
    ranked = sorted((abs(x), i) for i, x in enumerate(d))
    # average ranks (for tied |d|)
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
    """Two-proportion z test (two-sided)."""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) or 1e-12
    z = (p1 - p2) / se
    return {"p1": round(p1, 4), "p2": round(p2, 4), "diff": round(p1 - p2, 4),
            "z": round(z, 4), "p_value": round(2 * (1 - NormalDist().cdf(abs(z))), 6),
            "ci95_diff": [round(p1 - p2 - Z95 * se, 4), round(p1 - p2 + Z95 * se, 4)]}


# ---------------------------------------------------------------- reading records and extracting metrics

def load_jsonl(p: Path) -> list:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def per_item_metric(records: list, metric: str) -> dict:
    """Extract a per-item metric from records; returns {id: float} keyed by id (or pair_id)."""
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
            raise SystemExit(f"unknown metric: {metric}")
        out[key] = float(v)
    return out


def extract_pairs(a: dict, b: dict):
    keys = sorted(set(a) & set(b))
    return keys, [a[k] for k in keys], [b[k] for k in keys]


def collapse_rate(records: list) -> dict:
    """Answer collapse (share of the most frequent answer) per task."""
    by_task = {}
    for r in records:
        v = r.get("parsed_answer")
        if v is None:
            continue
        by_task.setdefault(r["task"], []).append(json.dumps(v, ensure_ascii=False))
    return {t: round(Counter(vs).most_common(1)[0][1] / len(vs), 4) for t, vs in sorted(by_task.items())}


# ---------------------------------------------------------------- subcommands

def cmd_selftest() -> int:
    ok = True

    def check(name, got, exp, tol=1e-6):
        nonlocal ok
        good = abs(got - exp) <= tol if isinstance(exp, float) else got == exp
        ok &= good
        print(f"  {'✓' if good else '✗'} {name}: got={got} expect={exp}")

    print("wilson_ci(144,200):")
    lo, hi = wilson_ci(144, 200)
    check("lo", round(lo, 4), 0.6541, 5e-4)  # checked by hand: p̂=.72, z=1.96
    check("hi", round(hi, 4), 0.7776, 5e-4)

    print("binom_test(9,50,0.25):")
    r = binom_test(9, 50, 0.25, "greater")
    check("p", r["p_value"], round(sum(binom_pmf(i, 50, 0.25) for i in range(9, 51)), 6), 1e-9)
    r2 = binom_test(9, 50, 0.25, "less")
    check("less side ≈ 0.164 (recomputed T2 value)", round(r2["p_value"], 3), 0.164, 1e-3)

    print("binom_test(16,25,0.5) vs 6/25 (McNemar consistency):")
    check("m=binom(16,25,.5)", mcnemar_exact(16, 9)["p_value"],
          round(2 * min(binom_cdf(9, 25, 0.5), 1 - binom_cdf(15, 25, 0.5)), 6), 1e-9)

    print("mcnemar_exact(10,2) should be significant:")
    r = mcnemar_exact(10, 2)
    print("  ", r)
    ok &= r["p_value"] < 0.05

    print("two_proportion_test(30,100,20,100):")
    r = two_proportion_test(30, 100, 20, 100)
    print("  ", r)
    check("z", r["z"], round((0.3 - 0.2) / math.sqrt(0.25 * 0.75 * 0.02), 4), 1e-3)

    print("wilcoxon([6,3,1,-2,-4],[0]*5) hand-worked example:")
    r = wilcoxon_signed_rank([6, 3, 1, -2, -4], [0, 0, 0, 0, 0])
    print("  ", r)  # |d|=1,2,3,4,6 → ranks 1..5; positive differences 6,3,1 → ranks 5+3+1 = 9
    check("w_plus", r["w_plus"], 9.0)

    print("qwk perfect agreement = 1, full reversal = -1:")
    check("agreement", round(quadratic_weighted_kappa([(0, 0), (1, 1), (2, 2)]), 6), 1.0)
    check("reversal", round(quadratic_weighted_kappa([(0, 2), (1, 1), (2, 0)]), 6), -1.0)

    print("paired_bootstrap with a shift of 1.0 has a CI excluding 0:")
    r = paired_bootstrap([x + 1 for x in range(50)], list(range(50)))
    ok &= r["ci_excludes_zero"]
    print("  ", r)

    print("\nselftest:", "all passed ✓" if ok else "failures ✗")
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
    """S1 occlusion: box-level match loss, lesion vs random. The unit of analysis is a box matched in S0 (IoU≥thr)."""
    s0 = {r.get("pair_id") or r["id"]: r for r in load_jsonl(Path(args.s0))}
    thr = args.iou_thr
    rows = {"lesion": [0, 0], "random": [0, 0]}  # [lost, kept]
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
                if v >= thr:  # boxes matched at ≥thr in S0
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
    p.add_argument("--task", default=None, help="compare only this task (e.g. T4)")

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
