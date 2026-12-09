#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Skill-program runner: the evaluation side of DGM-style skill evolution.

A skill is an **executable program** (views + plan + answer_contract) interpreted by this script, not a piece of
free-text prompt. All seven vendors therefore share one code path, which keeps cross-model comparisons clean, and mutations
have a well-defined object to edit (the schema and rules are implemented in this file and in evolve.py).

Records have the format of eval_v3.run_one plus the fields skill_id / skill_hash / n_turns / turns[],
so stats_v3 / make_iiu can read them directly.

Usage:
  python skill_runner.py --skill skills/textbook_v1/skill.json \
      --subset splits_dgm/val --vendor zhipu --model glm-4.6v --no-thinking --limit-per-task 2
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_qwen3vl as ev  # noqa: E402  parser / scoring
import eval_v3 as ev3  # noqa: E402  vendor table / keys / throttling / summaries

from PIL import Image, ImageDraw  # noqa: E402

DEFAULT_DATA_ROOT = ev3.DEFAULT_LITE
ALLOWED_OPS = {
    "grid_overlay",
    "crop_frac",
    "autocontrast",
    "equalize",
    "rotate",
    "resize_long_side",
    "occlude_patch",
}
ALLOWED_GATES = {"always", "if_unparsed", "if_parsed_in"}
JPEG_QUALITY = 92
MAX_SIDE_DEFAULT = 1600

log = logging.getLogger("skill_runner")


# ---------------------------------------------------------------- skill loading


def load_skill(path: Path) -> tuple[dict, str]:
    skill = json.loads(path.read_text(encoding="utf-8"))
    for k in ("skill_id", "views", "plan", "answer_contract"):
        if k not in skill:
            sys.exit(f"skill is missing field {k}: {path}")

    names = set()
    for v in skill["views"]:
        if v["name"] in names:
            sys.exit(f"duplicate view name: {v['name']}")
        names.add(v["name"])
        for op in v.get("ops", []):
            if op.get("type") not in ALLOWED_OPS:
                sys.exit(f"operator not allowed: {op.get('type')} (see ALLOWED_OPS)")

    for st in skill["plan"]:
        for img in st.get("images", []):
            if img not in names:
                sys.exit(f"plan refers to an unknown view: {img}")
        gate = st.get("gate", "always")
        if gate not in ALLOWED_GATES:
            sys.exit(f"gate not allowed: {gate}")

    canon = json.dumps(skill, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return skill, hashlib.sha256(canon).hexdigest()


# ---------------------------------------------------------------- image operators


def _apply(img: Image.Image, op: dict) -> Image.Image:
    t = op["type"]
    if t == "grid_overlay":
        n = int(op.get("cells", 3))
        w, h = img.size
        canvas = img.convert("RGB")
        d = ImageDraw.Draw(canvas)
        for i in range(1, n):
            d.line([(w * i / n, 0), (w * i / n, h)], fill=(255, 0, 0), width=3)
            d.line([(0, h * i / n), (w, h * i / n)], fill=(255, 0, 0), width=3)
        d.rectangle([0, 0, w - 1, h - 1], outline=(255, 0, 0), width=3)
        for r in range(n):
            for c in range(n):
                d.text(
                    (w * c / n + 6, h * r / n + 4),
                    f"{chr(65 + r)}{c + 1}",
                    fill=(255, 255, 0),
                )
        return canvas
    if t == "crop_frac":
        x0, y0, x1, y1 = op.get("box", [0, 0, 1, 1])
        w, h = img.size
        return img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    if t == "autocontrast":
        from PIL import ImageOps

        return ImageOps.autocontrast(img.convert("RGB"))
    if t == "equalize":
        from PIL import ImageOps

        return ImageOps.equalize(img.convert("RGB"))
    if t == "rotate":
        return img.rotate(float(op.get("deg", 0)), expand=True)
    if t == "resize_long_side":
        px = int(op["px"])
        w, h = img.size
        s = px / max(w, h)
        return img.resize((max(1, int(w * s)), max(1, int(h * s))))
    if t == "occlude_patch":
        x0, y0, x1, y1 = op.get("box", [0, 0, 0.2, 0.2])
        canvas = img.convert("RGB").copy()
        w, h = canvas.size
        fill = tuple(op.get("fill", [0, 0, 0]))
        ImageDraw.Draw(canvas).rectangle(
            [int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)], fill=fill
        )
        return canvas
    raise ValueError(f"operator not implemented: {t}")


def build_view(img: Image.Image, ops: list) -> tuple[Image.Image, bool]:
    """Return (image, modified?). An unmodified image keeps the original bytes, exactly as in the baseline."""
    out = img
    for op in ops:
        out = _apply(out, op)
    return out, bool(ops)


def to_data_url(img: Image.Image, changed: bool, original_bytes: bytes | None) -> str:
    if not changed and original_bytes is not None:
        return "data:image/jpeg;base64," + base64.b64encode(original_bytes).decode()
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- parsing (same as eval_v3)


def parse_and_score(rec: dict, text: str) -> dict:
    if rec.get("grid_answer"):
        pred = ev3.parse_grid_cell(text)
        return {
            "parsed_answer": pred,
            "parse_ok": pred is not None,
            "score": {
                "exact": int(pred == rec["grid_answer"]),
                "pred_cell": pred,
                "gt_cell": rec["grid_answer"],
            },
        }
    if rec.get("Options"):
        letter = ev3.parse_letter(text, hi=chr(64 + len(rec["Options"])))
        val, _ = (None, None) if letter is None else ev3.mcq_native_value(rec, letter)
        pseudo = {
            "Task": rec["Task"],
            "Dataset": rec["Dataset"],
            "AnswerType": rec["AnswerType"],
            "Answer": rec["Answer"],
        }
        return {
            "parsed_letter": letter,
            "parsed_answer": val,
            "parse_ok": letter is not None,
            "mcq_letter_correct": int(letter == rec["AnswerLetter"]),
            "score": ev.score_item(pseudo, val) if val is not None else None,
        }
    meta = {
        "Task": rec["Task"],
        "Dataset": rec["Dataset"],
        "AnswerType": rec["AnswerType"],
    }
    parsed = ev.parse_answer(meta, text)
    scored = (
        ev.score_item({**meta, "Answer": rec["Answer"]}, parsed)
        if parsed is not None
        else None
    )
    return {"parsed_answer": parsed, "parse_ok": parsed is not None, "score": scored}


def contract_ok(text: str, skill: dict) -> bool:
    """Did the previous turn follow the answer contract? When the contract requires a marker, the marker decides; an empty detection list ("no fracture seen")
    is a valid prediction and must not be treated as a parse failure and asked again."""
    fmt = (skill.get("answer_contract") or {}).get("format", "") or ""
    if re.search(r"ANSWER", fmt, re.I):
        return bool(re.search(r"ANSWER\s*[:：]", text or "", re.I))
    return True


def strip_to_answer(text: str) -> str:
    """answer_contract.strip_reasoning: if an ANSWER: marker is present, keep only what follows it."""
    ms = list(re.finditer(r"ANSWER\s*[:：]", text or "", re.I))
    return text[ms[-1].start() :] if ms else (text or "")


# ---------------------------------------------------------------- one item


def render(tpl: str, rec: dict, skill: dict) -> str:
    safe = {
        "question": rec.get("Question", ""),
        "task_name": rec.get("TaskName", ""),
        "task": rec.get("Task", ""),
        "dataset": rec.get("Dataset", ""),
        "answer_type": rec.get("AnswerType", ""),
    }
    try:
        return tpl.format_map(safe)
    except (KeyError, IndexError):
        return tpl


def run_one(
    client,
    vendor,
    model,
    rec,
    subset_dir,
    data_root,
    skill,
    skill_hash,
    thinking,
    drop_images: bool = False,
) -> dict:
    img_path = ev3.resolve_image(subset_dir, data_root, rec)
    original_bytes = img_path.read_bytes() if img_path else None
    base_img = Image.open(img_path).convert("RGB") if img_path else None

    out = {
        "id": rec["ID"],
        "pair_id": rec.get("pair_id"),
        "subset": rec.get("subset") or subset_dir.name,
        "task": rec["Task"],
        "task_name": rec["TaskName"],
        "dataset": rec["Dataset"],
        "image": rec.get("Image"),
        "question": rec["Question"],
        "answer_type": rec["AnswerType"],
        "gt_answer": rec["Answer"],
        "model": model,
        "vendor": vendor.get("_name"),
        "thinking": thinking,
        "parser_version": ev3.PARSER_VERSION,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "skill_id": skill["skill_id"],
        "skill_hash": skill_hash,
    }
    if rec.get("Options"):
        out["options"] = rec["Options"]
        out["answer_letter"] = rec["AnswerLetter"]
    if rec.get("grid_answer"):
        out["grid_answer"] = rec["grid_answer"]

    view_cache: dict[str, str] = {}

    def url_for(name: str) -> str:
        if name not in view_cache:
            spec = next(v for v in skill["views"] if v["name"] == name)
            if base_img is None:
                raise ValueError(f"{rec['ID']} has no image but the plan needs view {name}")
            im, changed = build_view(base_img, spec.get("ops", []))
            view_cache[name] = to_data_url(im, changed, original_bytes)
        return view_cache[name]

    messages: list[dict] = []
    turns: list[dict] = []
    prev_text, prev_parse, prev_ok = (
        "",
        {"parsed_answer": None, "parse_ok": False},
        False,
    )
    usage_sum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    try:
        for st in skill["plan"]:
            gate = st.get("gate", "always")
            if gate == "if_unparsed" and prev_ok:
                continue
            if gate == "if_parsed_in" and str(prev_parse["parsed_answer"]) not in {
                str(x) for x in st.get("parsed_in", [])
            }:
                continue

            text = render(st.get("text", ""), rec, skill)
            if st.get("answer_contract"):
                text += "\n\n" + skill["answer_contract"].get("format", "")
            content = (
                []
                if drop_images
                else [
                    {"type": "image_url", "image_url": {"url": url_for(n)}}
                    for n in st.get("images", [])
                ]
            )
            content.append({"type": "text", "text": text})
            messages.append({"role": "user", "content": content})

            raw, reasoning, usage, latency, attempts, finish = ev3.chat_once(
                client, vendor, model, messages, thinking
            )
            for k in usage_sum:
                usage_sum[k] += usage.get(k) or 0
            messages.append({"role": "assistant", "content": raw})
            prev_text = raw
            prev_parse = parse_and_score(
                rec,
                strip_to_answer(raw)
                if skill["answer_contract"].get("strip_reasoning")
                else raw,
            )
            prev_ok = (
                contract_ok(raw, skill) and prev_parse["parsed_answer"] is not None
            )
            turns.append(
                {
                    "step": st.get("step"),
                    "images": st.get("images", []),
                    "response": raw,
                    "parsed": prev_parse["parsed_answer"],
                    "parse_ok": prev_parse["parse_ok"],
                    "finish_reason": finish,
                    "latency_s": latency,
                    "attempts": attempts,
                }
            )

        final_text = (
            strip_to_answer(prev_text)
            if skill["answer_contract"].get("strip_reasoning")
            else prev_text
        )
        out.update(
            {
                "raw_response": prev_text,
                "reasoning_content": None,
                "finish_reason": turns[-1]["finish_reason"] if turns else None,
                "latency_s": round(sum(t["latency_s"] for t in turns), 2),
                "attempts": max((t["attempts"] for t in turns), default=0),
                "n_turns": len(turns),
                "turns": turns,
                **{"usage_" + k: v for k, v in usage_sum.items()},
            }
        )
        abstain = (
            skill.get("abstain_policy", {}).get("mode", "never") == "allow"
            and not prev_parse["parse_ok"]
        )
        out.update(prev_parse)
        out["abstained"] = bool(abstain)
        out["contract_ok"] = contract_ok(final_text, skill)
        if abstain:
            out.update({"parsed_answer": None, "parse_ok": True, "score": None})
    except Exception as e:  # noqa: BLE001
        out.update(
            {
                "raw_response": None,
                "parsed_answer": None,
                "score": None,
                "parse_ok": False,
                "error": f"{type(e).__name__}: {str(e)[:300]}",
                "n_turns": len(turns),
                "turns": turns,
            }
        )
    return out


# ---------------------------------------------------------------- main


def dedupe(records: list[dict]) -> list[dict]:
    """Keep one record per id: a non-error record first, otherwise the last one written."""
    best: dict[str, dict] = {}
    for r in records:
        cur = best.get(r["id"])
        if cur is None or (cur.get("error") and not r.get("error")):
            best[r["id"]] = r
    return list(best.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True, help="path to skill.json")
    ap.add_argument("--subset", default=None, help="split directory (containing annotations.jsonl)")
    ap.add_argument(
        "--records",
        default=None,
        help="a jsonl file directly (splits_dgm/dev|val|test.jsonl)",
    )
    ap.add_argument("--vendor", default="zhipu", choices=sorted(ev3.VENDORS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--limit-per-task", type=int, default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--rpm", type=int, default=None)
    ap.add_argument("--workers", type=int, default=ev3.WORKERS)
    ap.add_argument("--run-tag", default=None)
    ap.add_argument(
        "--no-image",
        action="store_true",
        help="send the skill text without the image (for the S2 text-only arm)",
    )
    ap.add_argument("--out-dir", type=Path, default=ev3.OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.subset and not args.records:
        ap.error("give --subset or --records")

    ev3.RATE["rpm"] = args.rpm
    skill, skill_hash = load_skill(Path(args.skill))
    vendor = dict(ev3.VENDORS[args.vendor])
    vendor["_name"] = args.vendor
    model = args.model or vendor["model"]
    thinking = not args.no_thinking
    mode = "thinking" if thinking else "base"

    if args.records:
        recs = ev3.load_jsonl(Path(args.records))
        subset_dir = Path(args.records).resolve().parent
        data_root = args.data_root.resolve()
        for r in recs:
            r["subset"] = Path(args.records).stem
    else:
        subset_dir, recs, data_root = ev3.load_target(args.subset, args.data_root)
    if args.limit_per_task:
        picked = []
        for t in ev.TASKS:
            picked += [r for r in recs if r["Task"] == t][: args.limit_per_task]
        recs = picked

    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model)
    model_dir = args.out_dir / slug
    (model_dir / "records").mkdir(parents=True, exist_ok=True)
    (model_dir / "logs").mkdir(exist_ok=True)
    split_name = (recs[0].get("subset") if recs else None) or subset_dir.name
    stem = f"{split_name}-skill-{skill['skill_id']}" + (
        f"-{args.run_tag}" if args.run_tag else ""
    )
    records_path = model_dir / "records" / f"{stem}.jsonl"

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(
                model_dir / "logs" / f"skill_{stem}_{datetime.now():%Y%m%d_%H%M%S}.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )

    from collections import Counter

    log.info(
        "skill %s (%s…, %d steps) | %s × %d items %s",
        skill["skill_id"],
        skill_hash[:12],
        len(skill["plan"]),
        model,
        len(recs),
        dict(sorted(Counter(r["Task"] for r in recs).items())),
    )

    for r in recs:
        ip = ev3.resolve_image(subset_dir, data_root, r)
        if ip is not None and not ip.exists():
            sys.exit(f"missing image: {r['ID']} -> {ip}")

    if args.dry_run:
        log.info("dry run finished, no API calls made. Records would go to %s", records_path)
        return

    prior = dedupe(ev3.load_jsonl(records_path)) if records_path.exists() else []
    done = {r["id"] for r in prior if not r.get("error")}
    todo = [r for r in recs if r["ID"] not in done]
    if args.max_items:
        todo = todo[: args.max_items]
    log.info("done %d, to run %d", len(done), len(todo))

    from openai import OpenAI

    client = OpenAI(
        api_key=ev3.load_key(vendor),
        base_url=vendor["base_url"],
        timeout=180,
        max_retries=0,
    )
    sample_ids = {r["ID"] for r in recs}
    t0 = time.time()
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        records_path.open("a", encoding="utf-8") as fout,
    ):
        futs = {
            pool.submit(
                run_one,
                client,
                vendor,
                model,
                r,
                subset_dir,
                data_root,
                skill,
                skill_hash,
                thinking,
                args.no_image,
            ): r
            for r in todo
        }
        for n, fut in enumerate(as_completed(futs), 1):
            rec_out = fut.result()
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            fout.flush()
            if rec_out.get("error"):
                log.info(
                    "[%d/%d] %s FAIL %s",
                    n,
                    len(todo),
                    rec_out["id"],
                    rec_out["error"][:100],
                )
            elif n % 20 == 0 or n == len(todo):
                log.info(
                    "[%d/%d] %.0f%% | %.1f min",
                    n,
                    len(todo),
                    100 * n / max(len(todo), 1),
                    (time.time() - t0) / 60,
                )

    records = [r for r in dedupe(ev3.load_jsonl(records_path)) if r["id"] in sample_ids]
    summary = ev3.summarize(records, model)
    summary.update({"skill_id": skill["skill_id"], "skill_hash": skill_hash})
    (model_dir / f"summary_{stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("summary -> %s", model_dir / f"summary_{stem}.json")


if __name__ == "__main__":
    main()
