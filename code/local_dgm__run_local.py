#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a skill program on a local Ollama model (local DGM experiments).

Same skill schema and parsing as skill_runner; only the remote API is replaced by Ollama /api/chat.
Only message.content is used, never message.thinking.

  python run_local.py --model qwen2.5vl:7b --skill ../experiments/dgm-skill/skills/identity/skill.json \
      --records subset_240.jsonl --out runs/qwen2.5vl7b --tag baseline
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
QE = HERE
sys.path.insert(0, str(QE))
import eval_qwen3vl as ev  # noqa: E402
import skill_runner as sr  # noqa: E402

OLLAMA = "http://127.0.0.1:11434/api/chat"
SYSTEM = "Answer directly and concisely. Do not show any reasoning."
THINK_OFF = {"qwen3.5:4b"}
NUM_PREDICT = 1024
DATA_ROOT = paths.LITE


def call_ollama(
    model: str, messages: list[dict], retries: int = 3, num_predict: int = NUM_PREDICT
) -> tuple[str, int, float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"num_predict": num_predict, "temperature": 0},
    }
    if model in THINK_OFF:
        payload["think"] = False
    last = RuntimeError("not called")
    for i in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(
                OLLAMA,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode())
            msg = r.get("message", {})
            return (
                msg.get("content") or "",
                len(msg.get("thinking") or ""),
                time.time() - t0,
            )
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise last


def b64_of(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def run_one(model: str, rec: dict, skill: dict, skill_hash: str, num_predict: int = NUM_PREDICT) -> dict:
    out = {
        "id": rec["ID"],
        "task": rec["Task"],
        "task_name": rec.get("TaskName"),
        "dataset": rec.get("Dataset"),
        "question": rec["Question"],
        "answer_type": rec.get("AnswerType"),
        "gt_answer": rec.get("Answer"),
        "model": model,
        "skill_id": skill["skill_id"],
        "skill_hash": skill_hash,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    if rec.get("Options"):
        out["options"] = rec["Options"]
        out["answer_letter"] = rec["AnswerLetter"]
    if rec.get("grid_answer"):
        out["grid_answer"] = rec["grid_answer"]

    img_path = DATA_ROOT / rec["Image"]
    base_img = sr.Image.open(img_path).convert("RGB")
    orig = img_path.read_bytes()
    cache: dict[str, str] = {}

    def url(name: str) -> str:
        if name not in cache:
            spec = next(v for v in skill["views"] if v["name"] == name)
            im, changed = sr.build_view(base_img, spec.get("ops", []))
            cache[name] = sr.to_data_url(im, changed, orig).split(",", 1)[1]
        return cache[name]

    messages: list[dict] = [{"role": "system", "content": SYSTEM}]
    prev_text, prev_parse, prev_ok = (
        "",
        {"parsed_answer": None, "parse_ok": False},
        False,
    )
    turns = []
    for st in skill["plan"]:
        gate = st.get("gate", "always")
        if gate == "if_unparsed" and prev_ok:
            continue
        text = sr.render(st.get("text", ""), rec, skill)
        if st.get("answer_contract"):
            text += "\n\n" + skill["answer_contract"].get("format", "")
        messages.append(
            {
                "role": "user",
                "content": text,
                "images": [url(n) for n in st.get("images", [])],
            }
        )
        raw, think_len, dt = call_ollama(model, messages, num_predict=num_predict)
        messages.append({"role": "assistant", "content": raw})
        prev_text = raw
        body = (
            sr.strip_to_answer(raw)
            if skill["answer_contract"].get("strip_reasoning")
            else raw
        )
        prev_parse = sr.parse_and_score(rec, body)
        prev_ok = sr.contract_ok(raw, skill) and prev_parse["parsed_answer"] is not None
        turns.append(
            {
                "response": raw,
                "parsed": prev_parse["parsed_answer"],
                "parse_ok": prev_parse["parse_ok"],
                "thinking_chars": think_len,
                "latency_s": round(dt, 2),
            }
        )

    out.update(prev_parse)
    out.update(
        {
            "raw_response": prev_text,
            "n_turns": len(turns),
            "turns": turns,
            "latency_s": round(sum(t["latency_s"] for t in turns), 2),
            "thinking_chars": sum(t["thinking_chars"] for t in turns),
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-predict", type=int, default=NUM_PREDICT)
    args = ap.parse_args()

    skill, skill_hash = sr.load_skill(Path(args.skill))
    recs = [json.loads(l) for l in open(args.records, encoding="utf-8") if l.strip()]
    if args.limit:
        recs = recs[: args.limit]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{args.tag}.jsonl"
    done = set()
    if path.exists():
        for l in path.open(encoding="utf-8"):
            try:
                r = json.loads(l)
                if not r.get("error"):
                    done.add(r["id"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in recs if r["ID"] not in done]
    print(
        f"{args.model} | skill {skill['skill_id']} | done {len(done)} | to run {len(todo)}",
        flush=True,
    )

    t0 = time.time()
    with path.open("a", encoding="utf-8") as f:
        for i, rec in enumerate(todo, 1):
            try:
                row = run_one(args.model, rec, skill, skill_hash, args.num_predict)
            except Exception as e:  # noqa: BLE001
                row = {
                    "id": rec["ID"],
                    "task": rec["Task"],
                    "model": args.model,
                    "error": f"{type(e).__name__}: {str(e)[:200]}",
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(
                    f"  [{i}/{len(todo)}] {el / 60:.1f} min, {el / i:.2f}s/item",
                    flush=True,
                )
    print(f"done -> {path}", flush=True)


if __name__ == "__main__":
    main()
