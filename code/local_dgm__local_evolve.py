#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local DGM evolution loop (Ollama version).

Reuses the action space, prompts and judge of code/evolve.py; only
evaluation is replaced by run_local.py and mutation by an Ollama text call.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
log = logging.getLogger(__name__)
QE = HERE
sys.path.insert(0, str(QE))
import evolve as EV  # noqa: E402
import skill_runner as SR  # noqa: E402
import skill_stats as ST  # noqa: E402

OLLAMA = "http://127.0.0.1:11434/api/chat"


def ollama_text(model: str, prompt: str, tries: int = 3) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "num_predict": 4096 if model.startswith("qwen3-vl") else 1024,
            "temperature": 0,
        },
    }
    if model.startswith("qwen3.5"):
        payload["think"] = False
    if model.startswith("qwen3-vl"):
        # with the chat template this model thinks without end on text prompts that ask for a choice;
        # raw mode with a prefilled assistant turn bypasses the template and returns a valid action within 9 s
        body = {
            "model": model,
            "prompt": prompt.rstrip() + '\n\nAssistant: {"action":"',
            "raw": True,
            "stream": False,
            "options": {"num_predict": 512, "num_ctx": 16384, "temperature": 0},
        }
        last = RuntimeError("not called")
        for i in range(tries):
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                r = json.loads(urllib.request.urlopen(req, timeout=900).read().decode())
                return '{"action":"' + (r.get("response") or "")
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 * (i + 1))
        raise last
    last = RuntimeError("not called")
    for i in range(tries):
        try:
            req = urllib.request.Request(
                OLLAMA,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            r = json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
            return (r.get("message", {}).get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise last


def load_run(path: Path) -> dict:
    return ST.load_run(path)


def evaluate(
    model: str, skill_path: Path, records: Path, outdir: Path, tag: str
) -> Path:
    cmd = [
        sys.executable,
        str(HERE / "run_local.py"),
        "--model",
        model,
        "--skill",
        str(skill_path),
        "--records",
        str(records),
        "--out",
        str(outdir),
        "--tag",
        tag,
    ]
    if model.startswith("qwen3-vl"):
        # this model always thinks; the default 1024-token budget leaves many T4-T6 items unscorable
        cmd += ["--num-predict", "2048"]
    subprocess.run(
        cmd,
        check=True,
        cwd=str(HERE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    return outdir / f"{tag}.jsonl"


def judge(cand_path: Path, base_path: Path, floor: float) -> dict:
    return EV.judge(cand_path, base_path, floor)


def current_state(parent: dict) -> str:
    gates = [
        (st.get("step"), st.get("gate", "always")) for st in parent.get("plan", [])
    ]
    views = [v["name"] for v in parent.get("views", [])]
    return (
        f"views={views}; gates={gates}; "
        f"abstain={parent.get('abstain_policy', {}).get('mode')}; "
        f"contract_len={len((parent.get('answer_contract') or {}).get('format', ''))}"
    )


def mutate_local(
    parent: dict, failures: str, state, model: str, attempt: int
) -> tuple[dict, str]:
    return _mutate(
        parent, failures, state, attempt, lambda prompt: ollama_text(model, prompt)
    )


def mutate_api(
    parent: dict, failures: str, state, model: str, attempt: int
) -> tuple[dict, str]:
    import eval_v3 as ev3
    from openai import OpenAI

    vendor = dict(ev3.VENDORS["zhipu"])
    client = OpenAI(
        api_key=ev3.load_key(vendor),
        base_url=vendor["base_url"],
        timeout=180,
        max_retries=0,
    )

    def propose(prompt: str) -> str:
        content, _reasoning, usage, _lat, _att, _fin = ev3.chat_once(
            client, vendor, model, [{"role": "user", "content": prompt}], thinking=False
        )
        log.info("api proposal tokens=%s", usage.get("total_tokens"))
        return content

    return _mutate(parent, failures, state, attempt, propose)


def _mutate(parent, failures, state, attempt, propose) -> tuple[dict, str]:
    history = (
        "\n\nCurrent settings (do NOT propose a value already in effect): "
        + current_state(parent)
    )
    for _ in range(3):
        prompt = (
            EV.MUTATION_PROMPT.format(
                ops=", ".join(sorted(SR.ALLOWED_OPS)),
                skill=json.dumps(parent, ensure_ascii=False, indent=2),
                failures=failures,
                history=EV.history_block(state),
            )
            + history
        )
        try:
            raw = propose(prompt)
        except Exception:
            break
        cand = EV.extract_json(raw)
        if not cand:
            history = "\n\nYour previous reply was not valid JSON."
            continue
        act = cand
        cand = EV.apply_action(parent, act)
        if cand is None:
            history = "\n\nYour action or params were invalid (1-based step index, op whitelist)."
            continue
        cand.setdefault("skill_id", parent["skill_id"] + "_m")
        diffs = EV.changed_sections(parent, cand)
        if not diffs:
            history = (
                "\n\nThat edit was a no-op: the value is already in effect. "
                + current_state(parent)
            )
            continue
        tmp = paths.LOCAL / "_probe.json"
        tmp.write_text(json.dumps(cand, ensure_ascii=False), encoding="utf-8")
        try:
            SR.load_skill(tmp)
        except SystemExit:
            tmp.unlink(missing_ok=True)
            history = "\n\nYour previous reply used an op outside the whitelist."
            continue
        tmp.unlink(missing_ok=True)
        return cand, f"llm:{diffs[0]}"
    return EV.fallback_mutation(parent, attempt), "fallback"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seed-skill", default=str(QE / "skills" / "textbook_v1" / "skill.json")
    )
    ap.add_argument("--records", default=str(paths.DERIVED / "subset_240.jsonl"))
    ap.add_argument("--model", default="qwen2.5vl:7b")
    ap.add_argument("--evolver", default="qwen3.5:4b")
    ap.add_argument(
        "--evolver-api",
        default="",
        help="if set, use this API model (Zhipu) as the proposer, e.g. glm-4.6v",
    )
    ap.add_argument(
        "--base", default=str(paths.LOCAL / "runs" / "qwen2_5vl_7b" / "baseline.jsonl")
    )
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--state-dir", default=str(paths.LOCAL / "evolve"))
    ap.add_argument("--noise-floor", type=float, default=0.10)
    args = ap.parse_args()

    sd = Path(args.state_dir)
    sd.mkdir(parents=True, exist_ok=True)
    state = EV.State(sd)
    slug = args.model.replace(":", "_").replace(".", "_")
    # one model serves several experiments; without a suffix a run would resume the previous run's records and mistake another skill's records for its own
    if args.evolver_api:
        slug += "_" + args.evolver_api.replace(":", "_").replace(".", "_")
    runs = paths.LOCAL / "runs" / slug

    if not state.data["candidates"]:
        sid = "gen0_seed"
        skill, h = SR.load_skill(Path(args.seed_skill))
        (sd / "skills" / sid).mkdir(parents=True, exist_ok=True)
        state.skill_path(sid).write_text(
            json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        p = evaluate(
            args.model, state.skill_path(sid), Path(args.records), runs, f"seed_{sid}"
        )
        res = judge(p, Path(args.base), args.noise_floor)
        state.add(
            {
                "id": sid,
                "gen": 0,
                "parent": None,
                "mutation": "seed",
                "accepted": True,
                "result": res,
                "run": str(p),
                "created": time.strftime("%F %T"),
            }
        )
        print(
            f"[gen0] seed z={res['z_median']:+.4f} tasks={res['n_tasks']} n={res['n_items']}",
            flush=True,
        )

    for g in range(1, args.generations + 1):
        for c in range(args.candidates):
            cid = f"gen{g}_c{c}"
            if any(x["id"] == cid for x in state.data["candidates"]):
                continue
            parent_id = EV.select_parent(
                state, __import__("random").Random(hash((g, c)) & 0xFFFF)
            )
            parent = state.by_id(parent_id)
            parent_skill = json.loads(
                state.skill_path(parent_id).read_text(encoding="utf-8")
            )
            fails = (
                EV.failure_cases(load_run(Path(parent["run"])), k=10)
                if parent.get("run")
                else ""
            )
            if args.evolver_api:
                cand, how = mutate_api(
                    parent_skill, fails, state, args.evolver_api, c
                )
            else:
                cand, how = mutate_local(
                    parent_skill, fails, state, args.evolver, c
                )
            cdir = sd / "skills" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            state.skill_path(cid).write_text(
                json.dumps(cand, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            p = evaluate(
                args.model, state.skill_path(cid), Path(args.records), runs, f"ev_{cid}"
            )
            res = judge(p, Path(args.base), args.noise_floor)
            state.add(
                {
                    "id": cid,
                    "gen": g,
                    "parent": parent_id,
                    "mutation": how,
                    "accepted": res["accepted"],
                    "result": res,
                    "run": str(p),
                    "created": time.strftime("%F %T"),
                }
            )
            print(
                f"[{cid}] ← {parent_id} ({how}) z={res['z_median']:+.4f} acc={res['accepted']}",
                flush=True,
            )

    print(
        f"done: {len(state.data['candidates'])} candidates, best={state.data['best']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
