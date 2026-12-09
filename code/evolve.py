#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DGM-lite 进化回路（预设协议 §4）。

每一代：选 parent → 从 parent 的失败样本生成一个单点变异 → 在 val 上评估 →
按四条 accept 规则判定 → 入归档。全部状态落盘，可中断续跑。

  python evolve.py --seed-skill skills/textbook_v1/skill.json \
      --base-records records/glm-4.6v/records/OrthoBench-VG-lite-base.jsonl \
      --vendor zhipu --model glm-4.6v --generations 12 --candidates 2

  # 冒烟（每任务 8 条、1 代 1 候选）
  python evolve.py ... --max-items 48 --generations 1 --candidates 1 --state-dir evolve_state_smoke
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import eval_v3 as ev3  # noqa: E402
import skill_runner as sr  # noqa: E402
import skill_stats as st  # noqa: E402
import stats_v3 as stats  # noqa: E402

VAL = paths.DGM / "splits_dgm" / "val.jsonl"
BASE_RECORDS = (
    paths.RUNS / "glm-4.6v" / "records" / "OrthoBench-VG-lite-base.jsonl"
)

MUTATION_PROMPT = """You are choosing ONE edit to a skill program for a vision-language model reading musculoskeletal radiographs.

The program: views (named image views, each a list of ops), plan (ordered steps, each with images / text / gate), answer_contract (output format), abstain_policy.

Allowed ops: {ops}.
Allowed gates: always | if_unparsed | if_parsed_in.

Current skill:
{skill}

Failure cases (question / model answer / ground truth):
{failures}

Recent attempts and their outcomes:
{history}

If an action above was already tried and rejected, choose a DIFFERENT action unless you can state a concrete reason the same action would now work.

Choose exactly one edit that targets the dominant failure pattern, and reply with a single JSON object of this form:
{{"action": "<name>", "params": {{...}}, "reason": "<one sentence>"}}

Action names and params:
- add_view_step: {{"op": "<op name>", "op_params": {{...}}, "gate": "<gate>", "instruction": "<text using {{question}}>"}}
- add_selfcheck_step: {{"instruction": "<text using {{question}}>", "gate": "<gate>"}}
- set_gate: {{"step": <1-based index>, "gate": "<gate>"}}
- set_answer_contract: {{"format": "<the exact closing line you require>"}}
- set_abstain: {{"mode": "allow" | "never"}}
- remove_step: {{"step": <1-based index>}}

Return ONLY the JSON object. No prose, no markdown fence."""


ACTIONS = {
    "add_view_step",
    "add_selfcheck_step",
    "set_gate",
    "set_answer_contract",
    "set_abstain",
    "remove_step",
}


def apply_action(skill: dict, act: dict) -> dict | None:
    """把一次动作机械地作用到技能上；越界则返回 None（不改半截）。"""
    name, p = act.get("action"), act.get("params") or {}
    if name not in ACTIONS:
        return None
    s = json.loads(json.dumps(skill))
    plan = s["plan"]
    try:
        if name == "add_view_step":
            vname = f"v{len(s['views']) + 1}"
            s["views"].append(
                {
                    "name": vname,
                    "ops": [{"type": p["op"], **(p.get("op_params") or {})}],
                }
            )
            plan.append(
                {
                    "step": len(plan) + 1,
                    "images": ["orig", vname],
                    "text": p["instruction"],
                    "gate": p.get("gate", "always"),
                    "answer_contract": True,
                }
            )
        elif name == "add_selfcheck_step":
            plan.append(
                {
                    "step": len(plan) + 1,
                    "images": ["orig"],
                    "text": p["instruction"],
                    "gate": p.get("gate", "always"),
                    "answer_contract": True,
                }
            )
        elif name == "set_gate":
            plan[int(p["step"]) - 1]["gate"] = p["gate"]
        elif name == "set_answer_contract":
            s["answer_contract"]["format"] = p["format"]
        elif name == "set_abstain":
            s["abstain_policy"] = {"mode": p.get("mode", "never")}
        elif name == "remove_step":
            if len(plan) <= 1:
                return None
            plan.pop(int(p["step"]) - 1)
            for i, st in enumerate(plan, 1):
                st["step"] = i
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    s["skill_id"] = skill["skill_id"]
    return s


# ---------------------------------------------------------------- 落盘


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class State:
    def __init__(self, root: Path):
        self.root = root
        (root / "skills").mkdir(parents=True, exist_ok=True)
        (root / "evals").mkdir(parents=True, exist_ok=True)
        self.path = root / "state.json"
        self.data = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists()
            else {
                "created": now(),
                "generation": 0,
                "candidates": [],
                "accepted": [],
                "best": None,
            }
        )
        self.archive = root / "archive.jsonl"

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add(self, cand: dict) -> None:
        self.data["candidates"].append(cand)
        if cand.get("accepted"):
            self.data["accepted"].append(cand["id"])
            self.data["best"] = cand["id"]
        with self.archive.open("a", encoding="utf-8") as f:
            f.write(json.dumps(cand, ensure_ascii=False) + "\n")
        self.save()

    def skill_path(self, cid: str) -> Path:
        return self.root / "skills" / cid / "skill.json"

    def by_id(self, cid: str) -> dict:
        return next(c for c in self.data["candidates"] if c["id"] == cid)


# ---------------------------------------------------------------- 评估


def make_val_slice(max_items: int, out: Path) -> Path:
    rows = [json.loads(line) for line in VAL.open(encoding="utf-8") if line.strip()]
    if max_items and max_items < len(rows):
        per = max(1, max_items // len(st.TASKS))
        rows = [r for t in st.TASKS for r in [x for x in rows if x["Task"] == t][:per]]
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def skill_hash_of(skill_path: Path) -> str:
    import hashlib
    skill = json.loads(Path(skill_path).read_text(encoding="utf-8"))
    canon = json.dumps(skill, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def evaluate(state: State, cid: str, skill_path: Path, val_slice: Path, args) -> Path:
    out_dir = state.root / "runs"
    cmd = [
        sys.executable,
        str(HERE / "skill_runner.py"),
        "--skill",
        str(skill_path),
        "--records",
        str(val_slice),
        "--vendor",
        args.vendor,
        "--model",
        args.model,
        "--no-thinking",
        "--workers",
        str(args.workers),
        "--out-dir",
        str(out_dir),
        "--run-tag",
        cid,
    ]
    if args.rpm:
        cmd += ["--rpm", str(args.rpm)]
    # 崩溃重启后同一 cid 可能被重新变异成不同技能，旧记录必须作废
    slug0 = re.sub(r"[^A-Za-z0-9._-]+", "--", args.model)
    rec_dir = out_dir / slug0 / "records"
    want = skill_hash_of(skill_path)
    for f in rec_dir.glob(f"*{cid}*.jsonl"):
        try:
            first = json.loads(f.open(encoding="utf-8").readline())
        except (json.JSONDecodeError, StopIteration):
            continue
        if first.get("skill_hash") and first["skill_hash"] != want:
            stale = f.with_suffix(".stale.jsonl")
            f.replace(stale)
            print(f"  [{cid}] 旧记录 skill_hash 不匹配，已改名 {stale.name}")
    subprocess.run(
        cmd,
        check=True,
        cwd=str(HERE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", args.model)
    hits = sorted((out_dir / slug / "records").glob(f"*-{cid}.jsonl"))
    if not hits:
        raise RuntimeError(f"找不到 {cid} 的评估记录")
    return hits[-1]


def judge(cand_run: Path, base_run: Path, noise_floor: float) -> dict:
    base = st.load_run(base_run)
    cand = st.load_run(cand_run)
    by_task = st.task_deltas(base, cand)
    summary = st.summarize(by_task, target_n=len(cand))
    if "z_p05" not in summary:  # 全部条目不可评分时 summarize 只返回 n_tasks=0
        summary.update({"z_median": float("-inf"), "z_p05": float("-inf"),
                        "per_task_mean": {}, "per_task_flip": {}, "n_items": 0, "n_tasks": 0})

    degraded = []
    for t, vals in by_task.items():
        wins = sum(1 for x in vals if x > 0)
        losses = sum(1 for x in vals if x < 0)
        if losses == 0:
            continue
        m = stats.mcnemar_exact(losses, wins)
        if m["p_value"] < 0.05 and losses > wins:
            degraded.append(
                {"task": t, "losses": losses, "wins": wins, "p": m["p_value"]}
            )

    n_c, n_b = len(cand), len(base)
    pf_c = sum(1 for r in cand.values() if not r.get("parse_ok")) / max(n_c, 1)
    pf_b = sum(1 for r in base.values() if not r.get("parse_ok")) / max(n_b, 1)

    scored_by_task = collections.Counter()
    total_by_task = collections.Counter()
    for r in cand.values():
        total_by_task[r["task"]] += 1
        if isinstance(r.get("score"), dict):
            scored_by_task[r["task"]] += 1
    scorable_ok = all(total_by_task[t] == 0 or scored_by_task[t] / total_by_task[t] >= 0.95
                      for t in st.TASKS)

    rules = {
        "all_six_tasks": len([t for t in st.TASKS if by_task.get(t)]) == 6,
        "scorable_rate_95": scorable_ok,
        "ci_lower_gt_0": summary["z_p05"] > 0,
        "no_task_degraded": not degraded,
        "parse_fail_ok": (pf_c - pf_b) <= 0.02,
        "above_noise": summary["z_median"] >= 2 * noise_floor,
    }
    summary.update(
        {
            "rules": rules,
            "accepted": all(rules.values()),
            "degraded": degraded,
            "parse_fail_rate": round(pf_c, 4),
            "parse_fail_rate_base": round(pf_b, 4),
            "n": n_c,
        }
    )
    return summary


def pareto_front(state) -> list[str]:
    """按任务的 Pareto 前沿：没有任何候选在所有任务上都不劣于它且至少一项更好。"""
    rows = [(c["id"], (c.get("result") or {}).get("per_task_mean") or {})
            for c in state.data["candidates"]
            if (c.get("result") or {}).get("n_tasks") == 6]
    if not rows:
        return []
    tasks = set().union(*[set(t) for _, t in rows])
    front = []
    for cid, t in rows:
        dominated = any(
            oid != cid
            and all(o.get(k, 0) >= t.get(k, 0) for k in tasks)
            and any(o.get(k, 0) > t.get(k, 0) for k in tasks)
            for oid, o in rows
        )
        if not dominated:
            front.append(cid)
    return front


def select_parent(state: "State", rng: random.Random) -> str:
    """按综合指数 softmax 从整个归档（含未 accept）采样 parent——开放式搜索的要点。"""
    front = set(pareto_front(state))
    pool = [c for c in state.data["candidates"]
            if c.get("result") and (c["id"] in front or not front)]
    if not pool:
        pool = [c for c in state.data["candidates"] if c.get("result")]
    if not pool:
        return "gen0_seed"
    zs = [c["result"].get("z_median", 0.0) for c in pool]
    top = max(zs)
    weights = [math.exp((z - top) / 0.5) for z in zs]
    return rng.choices(pool, weights=weights, k=1)[0]["id"]


# ---------------------------------------------------------------- 变异


def failure_cases(records: dict, k: int = 10) -> str:
    bad = []
    for r in records.values():
        s = r.get("score") or {}
        good = s.get("exact", s.get("f1", 0)) >= 1 if isinstance(s, dict) else False
        if not good:
            bad.append(r)
    # 按任务轮转取样：直接按 task 排序取前 k 会让 evolver 永远只看得到 T1 的失败
    by_task: dict[str, list[dict]] = {}
    for r in bad:
        by_task.setdefault(r.get("task", "?"), []).append(r)
    picked: list[dict] = []
    idx = 0
    while len(picked) < k:
        added = False
        for t in sorted(by_task):
            if idx < len(by_task[t]):
                picked.append(by_task[t][idx])
                added = True
                if len(picked) >= k:
                    break
        if not added:
            break
        idx += 1
    lines = []
    for r in picked:
        raw = (r.get("raw_response") or "").replace("\n", " ")
        head = raw[:240]
        tail = raw[-120:] if len(raw) > 240 else ""
        status = "parsed" if r.get("parse_ok") else "UNPARSEABLE"
        lines.append(
            f"- [{r['task']}] Q: {r['question'][:140]}\n"
            f"  model prefix: {head}\n"
            f"  model ending: {tail}\n"
            f"  GT: {r['gt_answer']} | parser: {status}"
        )
    return "\n".join(lines) or "(no failures)"


def call_evolver(args, prompt: str, tries: int = 3) -> str:
    """evolver 调用失败不能带崩整个回路——最终失败时退回确定性变异。"""
    from openai import OpenAI

    vendor = dict(ev3.VENDORS[args.evolver_vendor])
    vendor["_name"] = args.evolver_vendor
    client = OpenAI(
        api_key=ev3.load_key(vendor),
        base_url=vendor["base_url"],
        timeout=180,
        max_retries=0,
    )
    last: Exception = RuntimeError("evolver 未调用")
    for i in range(tries):
        try:
            content, *_ = ev3.chat_once(
                client,
                vendor,
                args.evolver_model,
                [{"role": "user", "content": prompt}],
                thinking=False,
            )
            return content
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  evolver 调用失败({type(e).__name__})，第 {i + 1}/{tries} 次")
            time.sleep(min(10 * (i + 1), 30))
    raise last


def extract_json(text: str) -> dict | None:
    """容错解析：去代码围栏；strict=False 允许字符串里出现字面换行（模型常这么干）。"""
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip().strip("`").strip()
    m = re.search(r"\{.*\}", t, re.S)
    body = m.group(0) if m else t
    try:
        return json.loads(body, strict=False)
    except json.JSONDecodeError:
        return None


def changed_sections(a: dict, b: dict) -> list[str]:
    return [
        k
        for k in ("views", "plan", "answer_contract", "abstain_policy")
        if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)
    ]


def fallback_mutation(skill: dict, i: int) -> dict:
    """LLM 变异不可用时的确定性单点变异，保证搜索不至于停摆。"""
    s = json.loads(json.dumps(skill))
    kinds = ["grid", "selfcheck", "contract", "abstain"]
    kind = kinds[i % len(kinds)]
    if kind == "grid":
        if not any(v["name"] == "grid" for v in s["views"]):
            s["views"].append(
                {"name": "grid", "ops": [{"type": "grid_overlay", "cells": 3}]}
            )
        s["plan"].append(
            {
                "step": len(s["plan"]) + 1,
                "images": ["orig", "grid"],
                "text": "Check the marked grid cells and answer again.\n\nQuestion: {question}",
                "gate": "if_unparsed",
                "answer_contract": True,
            }
        )
    elif kind == "selfcheck":
        s["plan"].append(
            {
                "step": len(s["plan"]) + 1,
                "images": ["orig"],
                "text": "Name the single radiographic feature that decides this question, "
                "then answer again.\n\nQuestion: {question}",
                "gate": "always",
                "answer_contract": True,
            }
        )
    elif kind == "contract":
        s["answer_contract"]["strip_reasoning"] = not s["answer_contract"].get(
            "strip_reasoning", False
        )
    else:
        s["abstain_policy"] = {"mode": "allow"}
    s["skill_id"] = skill["skill_id"] + f"_fb{i}"
    return s


def history_block(state, last: int = 5) -> str:
    """把最近几次变异的真实结果喂回 evolver；否则它会反复提同一个已知有害的改动。"""
    rows = [
        c for c in state.data["candidates"] if c.get("result") and c.get("gen", 0) > 0
    ][-last:]
    if not rows:
        return "(none yet)"
    out = []
    for c in rows:
        act = (c.get("mutation") or "").split("|")[0].replace("llm:", "")
        r = c["result"]
        verdict = "ACCEPTED" if c.get("accepted") else "rejected"
        out.append(
            f"- {act}: z={r.get('z_median', 0):+.3f} on {r.get('n_items')} items, {verdict}"
        )
    tried = {
        (c.get("mutation") or "").split("|")[0].replace("llm:", "")
        for c in state.data["candidates"]
    }
    untried = [a for a in sorted(ACTIONS) if a not in tried]
    if untried:
        out.append(f"- not yet tried: {', '.join(untried)}")
    return chr(10).join(out)


def mutate(parent_skill: dict, failures: str, args, attempt: int) -> tuple[dict, str]:
    """让 evolver 选一个动作；动作非法或改动面过大就带着理由重试，最多 3 次。"""
    history = ""
    for _ in range(3):
        prompt = (
            MUTATION_PROMPT.format(
                ops=", ".join(sorted(sr.ALLOWED_OPS)),
                skill=json.dumps(parent_skill, ensure_ascii=False, indent=2),
                failures=failures,
                history=history_block(args.state),
            )
            + history
        )
        try:
            act = extract_json(call_evolver(args, prompt))
        except Exception as e:  # noqa: BLE001
            print(f"  evolver 最终失败：{type(e).__name__}，改用确定性变异")
            break
        if not act:
            history = (
                chr(10) * 2
                + "Your previous reply was not valid JSON. Return only the JSON object."
            )
            continue
        cand = apply_action(parent_skill, act)
        if cand is None:
            history = (
                chr(10)
                * 2
                + "Your previous reply was rejected: the action or its params "
                "were invalid (check the 1-based step index and the op whitelist)."
            )
            continue
        diffs = changed_sections(parent_skill, cand)
        if not diffs:
            history = (
                chr(10) * 2 + "Your previous reply was rejected: it changed nothing. "
                "Pick an action that actually alters the skill."
            )
            continue
        tmp = args.state_dir / "_probe.json"
        tmp.write_text(json.dumps(cand, ensure_ascii=False), encoding="utf-8")
        try:
            sr.load_skill(tmp)
        except SystemExit:
            tmp.unlink(missing_ok=True)
            history = (
                chr(10)
                * 2
                + "Your previous reply was rejected: the resulting skill failed "
                "schema validation."
            )
            continue
        tmp.unlink(missing_ok=True)
        reason = str(act.get("reason", ""))[:160]
        return cand, f"llm:{act['action']}|{reason}"
    return fallback_mutation(parent_skill, attempt), "fallback"


# ---------------------------------------------------------------- 主回路


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seed-skill", default=str(paths.DGM / "skills" / "textbook_v1" / "skill.json")
    )
    ap.add_argument("--base-records", default=str(BASE_RECORDS))
    ap.add_argument("--vendor", default="zhipu")
    ap.add_argument("--model", default="glm-4.6v")
    ap.add_argument("--evolver-vendor", default=None)
    ap.add_argument("--evolver-model", default=None)
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--state-dir", type=Path, default=paths.DGM / "evolve_state")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rpm", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--confirm",
        action="store_true",
        help="搜索集通过后，再用全量 val 确认一次（预设协议修订 A3）",
    )
    ap.add_argument(
        "--placebo",
        action="store_true",
        help="C2 安慰剂回路：不产生任何改动，只测'什么都没改'时 accept 规则会不会误收",
    )
    args = ap.parse_args()
    args.evolver_vendor = args.evolver_vendor or args.vendor
    args.evolver_model = args.evolver_model or args.model
    args.state_dir = Path(args.state_dir)

    floor_p = paths.STATS / "noise_floor.json"
    if not floor_p.exists():
        sys.exit(
            "缺 derived/stats/noise_floor.json，先跑 noise_floor.py（预设协议 §4.5 硬闸门）"
        )
    noise_floor = json.loads(floor_p.read_text(encoding="utf-8"))["noise_floor"]

    state = State(args.state_dir)
    args.state = state
    val_slice = make_val_slice(
        args.max_items, args.state_dir / f"val_slice_{args.max_items or 'full'}.jsonl"
    )
    n_val = sum(1 for _ in val_slice.open(encoding="utf-8"))
    print(
        f"val 切片 {n_val} 条 | 噪声下限 {noise_floor:.4f} | accept 门槛 z≥{2 * noise_floor:.4f}"
    )

    if not state.data["candidates"]:
        seed_id = "gen0_seed"
        skill, _ = sr.load_skill(Path(args.seed_skill))
        (state.root / "skills" / seed_id).mkdir(parents=True, exist_ok=True)
        state.skill_path(seed_id).write_text(
            json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if args.dry_run:
            state.data["candidates"].append(
                {
                    "id": seed_id,
                    "gen": 0,
                    "parent": None,
                    "mutation": "seed",
                    "accepted": True,
                    "result": {},
                    "run": None,
                    "created": now(),
                }
            )
            state.data["best"] = seed_id
            print(f"[dry] 将评估种子 {seed_id}")
        else:
            run = evaluate(state, seed_id, state.skill_path(seed_id), val_slice, args)
            res = judge(run, Path(args.base_records), noise_floor)
            state.add(
                {
                    "id": seed_id,
                    "gen": 0,
                    "parent": None,
                    "mutation": "seed",
                    "accepted": True,
                    "result": res,
                    "run": str(run),
                    "created": now(),
                }
            )
            print(
                f"[gen0] 种子 z={res['z_median']:+.4f} (p05={res['z_p05']:+.4f}) "
                f"acc={res['accepted']} rules={res['rules']}"
            )

    for g in range(1, args.generations + 1):
        for c in range(args.candidates):
            cid = f"gen{g}_c{c}"
            if any(x["id"] == cid for x in state.data["candidates"]):
                continue
            parent_id = select_parent(state, random.Random(hash((g, c)) & 0xFFFF))
            parent = state.by_id(parent_id)
            parent_skill = json.loads(
                state.skill_path(parent_id).read_text(encoding="utf-8")
            )
            fails = (
                failure_cases(st.load_run(Path(parent["run"])), k=10)
                if parent.get("run")
                else ""
            )

            if args.dry_run:
                print(f"[dry] {cid} ← {parent_id}")
                continue

            if args.placebo:
                cand, how = json.loads(json.dumps(parent_skill)), "placebo:no-op"
            else:
                cand, how = mutate(parent_skill, fails, args, c)
            cand["skill_id"] = cid
            cdir = state.root / "skills" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            state.skill_path(cid).write_text(
                json.dumps(cand, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            run = evaluate(state, cid, state.skill_path(cid), val_slice, args)
            res = judge(run, Path(args.base_records), noise_floor)
            accepted = res["accepted"]
            if accepted and args.confirm and args.max_items:
                full = make_val_slice(0, args.state_dir / "val_slice_full.jsonl")
                crun = evaluate(state, cid + "_conf", state.skill_path(cid), full, args)
                cres = judge(crun, Path(args.base_records), noise_floor)
                res["confirm"] = cres
                accepted = cres["accepted"]
                print(
                    f"  [{cid}] 搜索集通过 → 全量确认 z={cres['z_median']:+.4f} "
                    f"accepted={accepted}"
                )
            res["accepted"] = accepted
            state.add(
                {
                    "id": cid,
                    "gen": g,
                    "parent": parent_id,
                    "mutation": how,
                    "accepted": accepted,
                    "result": res,
                    "run": str(run),
                    "created": now(),
                }
            )
            print(
                f"[{cid}] ← {parent_id} ({how}) z={res['z_median']:+.4f} "
                f"p05={res['z_p05']:+.4f} accepted={accepted} {res['rules']}"
            )

    print(
        f"\n归档：{len(state.data['candidates'])} 个候选，{len(state.data['accepted'])} 个 accepted"
    )
    print(f"best = {state.data['best']}")


if __name__ == "__main__":
    main()
