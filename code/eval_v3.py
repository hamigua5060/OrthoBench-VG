#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 evaluation runner (full lite benchmark and the S0-S4 subset experiments).

Main use (fixed on 2026-09-17): **the full lite set of 4,631 items × vision models from several vendors, non-thinking mode,
through the official APIs**, saving the reasoning trace and intermediate output of every item. The S1-S4 subset
experiments use the same runner (commands in README.md).

Features:
  - --vendor: one wrapper for vendors whose endpoints, key variables and thinking switches differ
  - --subset can point straight at a dataset directory (e.g. OrthoBench-VG-lite); derived/subsets/manifest is not required
  - records files carry the model name: records/{model}--{subset}-{mode}.jsonl
  - thinking runs save reasoning_content whenever the field is present

Usage:
  # full lite set × qwen3-vl-flash (non-thinking, main run):
  python eval_v3.py --vendor dashscope --subset ../data/orthobench-vg-lite --no-thinking
  # larger model from the same vendor:
  python eval_v3.py --vendor dashscope --model qwen3-vl-plus --subset ../data/orthobench-vg-lite --no-thinking
  # other vendors (once their keys are set):
  python eval_v3.py --vendor zhipu        --subset ../data/orthobench-vg-lite --no-thinking
  python eval_v3.py --vendor volcengine   --subset ../data/orthobench-vg-lite --no-thinking
  python eval_v3.py --vendor gemini       --subset ../data/orthobench-vg-lite --no-thinking
  # smoke test (2 items per task):
  python eval_v3.py --vendor dashscope --subset ../data/orthobench-vg-lite --no-thinking --limit-per-task 2
  # S0-S4 subsets:
  python eval_v3.py --subset S0-main --no-thinking
"""

import argparse
import base64
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths
sys.path.insert(0, str(HERE))
import eval_qwen3vl as ev  # noqa: E402  reuses the parser / scoring / summary

SUBSETS_ROOT = paths.SUBSETS
DEFAULT_LITE = paths.LITE
OUT_DIR = paths.RUNS
WORKERS = 12
PARSER_VERSION = "v3.2"

log = logging.getLogger("eval_v3")

# ---------------------------------------------------------------- vendor adapters
# the non-thinking switch differs by vendor; thinking mode is only used (optionally) with dashscope.
VENDORS = {
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3-vl-flash",
        "key_env": "DASHSCOPE_API_KEY",
        "key_file": "api_key.local.txt",
        "nothink_extra": {"enable_thinking": False},
        "think_extra": {"enable_thinking": True},
        "think_params": {"temperature": 0.6, "top_p": 0.95},
        "note": "Alibaba Cloud DashScope; for qwen3-vl-plus use the same key with --model",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4.6v",
        "key_env": "ZHIPU_API_KEY",
        "key_file": "key_zhipu.local.txt",
        "nothink_extra": {"thinking": {"type": "disabled"}},
        "think_extra": {"thinking": {"type": "enabled"}},
        "think_params": {},
        "note": "Zhipu BigModel; glm-4.6v-flash is free, use --model glm-4.6v-flash",
    },
    "volcengine": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-seed-1.6-vision",
        "key_env": "ARK_API_KEY",
        "key_file": "key_volcengine.local.txt",
        "nothink_extra": {"thinking": {"type": "disabled"}},
        "think_extra": {"thinking": {"type": "enabled"}},
        "think_params": {},
        "note": "Volcano Engine Ark; the model name is the one shown in the Ark console (may be an endpoint ID)",
    },
    # Gemini models were not evaluated (restricted access, strict free-tier limits); kimi-k3 was the closed-model upper-bound candidate
    "kimi": {
        "base_url": "https://api.moonshot.cn/v1",
        "model": "kimi-k3",
        "key_env": "KIMI_API_KEY",
        "key_file": "key_kimi.local.txt",
        "nothink_extra": {},
        "think_extra": {},
        "think_params": {},
        "note": "OpenAI compatible; endpoint and thinking switch as documented at platform.kimi.com (check in a smoke test); the old moonshot-v1-vision is retired",
    },
    "qianfan": {
        "base_url": "https://qianfan.baidubce.com/v2",
        "model": "ernie-4.5-turbo-vl",
        "key_env": "QIANFAN_API_KEY",
        "key_file": "key_qianfan.local.txt",
        "nothink_extra": {},
        "think_extra": {},
        "think_params": {},
        "note": "Baidu Qianfan v2 OpenAI-compatible layer; answers without thinking by default; bce-v3/ALTAK keys are used directly as Bearer tokens",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "key_env": "DEEPSEEK_API_KEY",
        "key_file": "key_deepseek.local.txt",
        "nothink_extra": {"thinking": {"type": "disabled"}},
        "think_extra": {},
        "think_params": {},
        "note": "tested 2026-09-17: image input ✓, thinking:{type:disabled} disables thinking ✓ (enable_thinking is not recognised);"
        " only deepseek-flash (vision) and deepseek-v4-pro (did not receive images, not a candidate) are offered; thinking is on by default and must be disabled explicitly",
    },
    "local": {
        # self-hosted (OpenAI-compatible vLLM / transformers server); any API key value works
        "base_url": os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8000/v1"),
        "model": "local-model",
        "key_env": "LOCAL_API_KEY",
        "key_file": "key_local.local.txt",
        "nothink_extra": {},
        "think_extra": {},
        "think_params": {},
        "allow_empty": True,
        "note": "self-hosted open weights; set the model name with --model, e.g. gemma-4-E4B-it",
    },
    "ling": {
        "base_url": "https://api.tbox.cn/api/llm/v1",
        "model": "ling-3.0-flash-vl",
        "key_env": "LING_API_KEY",
        "key_file": "key_ling.local.txt",
        "nothink_extra": {"thinking": {"type": "disabled"}},
        "think_extra": {},
        "think_params": {},
        "note": "Ant Ling Studio (tested 2026-09-18): images ✓, thinking:{type:disabled} disables thinking ✓ (by default it reasons in the reply"
        " until max_tokens truncates it, so it must be disabled); free quota of 500k tokens per day; the /models list is empty, call the model name directly",
    },
}


def load_key(vendor: dict) -> str:
    key = os.environ.get(vendor["key_env"], "")
    if not key:
        kf = HERE / vendor["key_file"]
        if kf.exists():
            key = kf.read_text(encoding="utf-8").strip()
    if not key:
        if vendor.get("allow_empty"):
            return "EMPTY"  # a local self-hosted server does not check the key
        sys.exit(f"{vendor['key_env']} not set (and no fallback {vendor['key_file']})")
    return key


# ---------------------------------------------------------------- messages and calls


def resolve_image(subset_dir: Path, data_root: Path, rec: dict) -> Path | None:
    if rec.get("image_root") == "none" or not rec.get("Image"):
        return None
    base = subset_dir if rec.get("image_root") == "subset" else data_root
    return (base / rec["Image"]).resolve()


def build_messages(rec: dict, img_b64: str | None) -> list:
    content = []
    if img_b64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            }
        )
    q = rec["Question"] + (CONFIDENCE_SUFFIX if CONF["on"] else "")
    content.append({"type": "text", "text": q})
    return [{"role": "user", "content": content}]


# free-tier rate limits (e.g. 10 RPM): global spacing between requests
import threading  # noqa: E402

_rate_lock = threading.Lock()
_next_ok = [0.0]
RATE = {"rpm": None}

# single-turn confidence elicitation (repeat-sampling runs): after the answer, a marked line reports a 0-100 confidence.
# The line is stripped before parse_answer so that the confidence number cannot leak into numeric answers such as T6 months.
CONF = {"on": False}
CONFIDENCE_SUFFIX = (
    "\n\nAfter giving your answer, add one final line of exactly this form:\n"
    "CONFIDENCE: <integer 0-100>\n"
    "where 0 means a total guess and 100 means complete certainty. "
    "Do not write anything after that line."
)


def rate_wait():
    rpm = RATE["rpm"]
    if not rpm:
        return
    interval = 60.0 / rpm
    with _rate_lock:
        now = time.time()
        start = max(now, _next_ok[0])
        _next_ok[0] = start + interval
        wait = start - now
    if wait > 0:
        time.sleep(wait)


def chat_once(client, vendor, model, messages: list, thinking: bool):
    """One chat call with throttling and retries; the caller supplies messages (shared by single-turn evaluation and multi-turn skills)."""
    extra = dict(vendor["think_extra"] if thinking else vendor["nothink_extra"])
    params = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8192}
    if thinking:
        params.update(vendor.get("think_params") or {})
    kwargs = {}
    if not thinking and vendor.get("nothink_effort"):
        kwargs["reasoning_effort"] = vendor["nothink_effort"]
    last: Exception = RuntimeError("call not made")
    for attempt in range(1, ev.MAX_ATTEMPTS + 1):
        try:
            rate_wait()
            t0 = time.time()
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=params["temperature"],
                top_p=params["top_p"],
                max_tokens=params["max_tokens"],
                extra_body=extra or None,
                **kwargs,
            )
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None)  # keep the reasoning trace
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
            return (
                content,
                reasoning,
                usage,
                round(time.time() - t0, 2),
                attempt,
                resp.choices[0].finish_reason,
            )
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < ev.MAX_ATTEMPTS:
                wait = min(2**attempt * 2, 30)
                log.warning(
                    "API failure (%s), retry %d, waiting %ds",
                    type(e).__name__,
                    attempt,
                    wait,
                )
                time.sleep(wait)
    raise last


def call_model(client, vendor, model, rec, img_b64, thinking: bool):
    return chat_once(client, vendor, model, build_messages(rec, img_b64), thinking)


# ---------------------------------------------------------------- MCQ / grid parsing


def parse_letter(text: str, hi: str = "I") -> str | None:
    """Extract the option letter with four fallback levels (A–hi)."""
    if not text:
        return None
    ms = re.findall(r"answers?\s*(?:is|:|=)\s*\**\s*([A-%s])\b" % hi, text, re.I)
    if ms:
        return ms[-1].upper()
    ms = re.findall(r"\**\s*\b([A-%s])\s*\.\s" % hi, text)  # "B. normal"
    if ms:
        return ms[-1].upper()
    ms = re.findall(r"(?<![A-Za-z0-9])([A-%s])(?![A-Za-z0-9])" % hi, text)
    return ms[-1].upper() if ms else None


def parse_grid_cell(text: str) -> str | None:
    if not text:
        return None
    v = re.findall(
        r"answers?\s*(?:is|:|=)\s*\**\s*([A-C])\s*-?\s*([1-3])\b", text, re.I
    )
    if not v:
        v = re.findall(r"(?<![A-Za-z0-9])([A-C])\s*-?\s*([1-3])(?![0-9])", text, re.I)
    return f"{v[-1][0].upper()}{v[-1][1]}" if v else None


def mcq_native_value(rec: dict, letter: str):
    """Letter → the task's native parsed value (scored by ev.score_item)."""
    opt = next((o for o in rec["Options"] if o["letter"] == letter), None)
    if opt is None:
        return None, None
    t = rec["Task"]
    if t == "T1":
        val = str(opt["value"])
    elif t == "T4":
        val = int(opt["value"])
    elif t == "T5" and rec["AnswerType"] == "integer":
        val = int(opt["value"])
    elif t == "T5":
        val = str(opt["value"])
    elif t == "T6":
        val = float(opt["value"] * 24 + 12)  # band-centre age in months
    elif t == "T3":
        val = ev.gt_ao_codes(
            str(opt["value"])
        )  # combined string → code list (scored like the open question)
    else:
        val = None
    return val, opt["value"]


# ---------------------------------------------------------------- one item


def run_one(client, vendor, model, rec, subset_dir, data_root, thinking: bool) -> dict:
    img_path = resolve_image(subset_dir, data_root, rec)
    img_b64 = base64.b64encode(img_path.read_bytes()).decode() if img_path else None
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
        "parser_version": PARSER_VERSION,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    if rec.get("Options"):
        out["options"] = rec["Options"]
        out["answer_letter"] = rec["AnswerLetter"]
    if rec.get("grid_answer"):
        out["grid_answer"] = rec["grid_answer"]
    try:
        content, reasoning, usage, latency, attempts, finish = call_model(
            client, vendor, model, rec, img_b64, thinking
        )
        parse_text, self_conf = content, None
        if CONF["on"]:
            conf_ms = list(
                re.finditer(r"CONFIDENCE\s*[:：]\s*(\d{1,3})", content or "", re.I)
            )
            if conf_ms:
                last = conf_ms[-1]
                try:
                    self_conf = max(0, min(100, int(last.group(1))))
                except ValueError:
                    self_conf = None
                parse_text = (content[: last.start()] + content[last.end() :]).rstrip()
        out.update(
            {
                "raw_response": content,
                "reasoning_content": reasoning,
                "finish_reason": finish,
                "latency_s": latency,
                "attempts": attempts,
                **{"usage_" + k: v for k, v in usage.items()},
            }
        )
        if CONF["on"]:
            out["elicit_confidence"] = True
            out["self_confidence"] = self_conf
        if rec.get("grid_answer"):  # S4
            pred = parse_grid_cell(parse_text)
            out.update(
                {
                    "parsed_answer": pred,
                    "parse_ok": pred is not None,
                    "score": {
                        "exact": int(pred == rec["grid_answer"]),
                        "pred_cell": pred,
                        "gt_cell": rec["grid_answer"],
                    },
                }
            )
        elif rec.get("Options"):  # S3-P2
            letter = parse_letter(parse_text, hi=chr(64 + len(rec["Options"])))
            val, raw_val = (
                (None, None) if letter is None else mcq_native_value(rec, letter)
            )
            pseudo = {
                "Task": rec["Task"],
                "Dataset": rec["Dataset"],
                "AnswerType": rec["AnswerType"],
                "Answer": rec["Answer"],
            }
            out.update(
                {
                    "parsed_letter": letter,
                    "parsed_answer": val,
                    "parse_ok": letter is not None,
                    "mcq_letter_correct": int(letter == rec["AnswerLetter"]),
                    "score": ev.score_item(pseudo, val) if val is not None else None,
                }
            )
        else:  # standard items (full lite / S0 / S1 / S2 / S3-P1 / S3-P3)
            parsed = ev.parse_answer(
                {
                    "Task": rec["Task"],
                    "Dataset": rec["Dataset"],
                    "AnswerType": rec["AnswerType"],
                },
                parse_text,
            )
            out.update(
                {
                    "parsed_answer": parsed,
                    "parse_ok": parsed is not None,
                    "score": ev.score_item(
                        {
                            "Task": rec["Task"],
                            "Dataset": rec["Dataset"],
                            "AnswerType": rec["AnswerType"],
                            "Answer": rec["Answer"],
                        },
                        parsed,
                    )
                    if parsed is not None
                    else None,
                }
            )
    except Exception as e:  # noqa: BLE001
        out.update(
            {
                "raw_response": None,
                "parsed_answer": None,
                "score": None,
                "parse_ok": False,
                "error": f"{type(e).__name__}: {str(e)[:300]}",
            }
        )
    return out


# ---------------------------------------------------------------- summary


def summarize(records: list[dict], model: str) -> dict:
    s = {
        "subset": records[0].get("subset") if records else None,
        "model": model,
        "total": len(records),
        "parser_version": PARSER_VERSION,
        "total_prompt_tokens": sum(r.get("usage_prompt_tokens") or 0 for r in records),
        "total_completion_tokens": sum(
            r.get("usage_completion_tokens") or 0 for r in records
        ),
        "n_truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
        "n_api_error": sum(1 for r in records if r.get("error")),
        "n_parse_fail": sum(
            1 for r in records if not r.get("error") and not r.get("parse_ok")
        ),
        "has_reasoning": sum(1 for r in records if r.get("reasoning_content")),
    }
    std = [r for r in records if not r.get("options") and not r.get("grid_answer")]
    if std:
        try:
            s["standard"] = ev.aggregate(std)["tasks"]
        except Exception as e:  # noqa: BLE001
            s["standard_error"] = f"{type(e).__name__}: {e}"
    mcq = [r for r in records if r.get("options")]
    if mcq:
        by_task = {}
        for t in ("T1", "T4", "T5", "T6"):
            rs = [r for r in mcq if r["task"] == t]
            if not rs:
                continue
            d = {
                "n": len(rs),
                "letter_acc": ev.mean([r["mcq_letter_correct"] for r in rs]),
            }
            if t == "T6":
                ok = [r for r in rs if r.get("parse_ok")]
                d["mae_bandcenter_months"] = ev.mean(
                    [r["score"]["abs_err"] for r in ok if r.get("score")]
                )
            by_task[t] = d
        s["mcq"] = by_task
    grid = [r for r in records if r.get("grid_answer")]
    if grid:
        ok = [r for r in grid if r.get("parse_ok")]
        s["grid"] = {
            "n": len(grid),
            "n_scored": len(ok),
            "gca_grid": ev.mean([r["score"]["exact"] for r in ok]),
            "cell_dist": {
                c: sum(1 for r in ok if r["score"]["pred_cell"] == c)
                for c in [
                    f"{chr(65 + r_)}{c_ + 1}" for r_ in range(3) for c_ in range(3)
                ]
            },
        }
    return s


# ---------------------------------------------------------------- loading


def load_jsonl(p: Path) -> list:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def load_target(name_or_path: str, data_root_arg: Path | None):
    """Return (data directory, records, data root). Accepts a derived/subsets name or any dataset directory (lite etc.)."""
    p = Path(name_or_path)
    if not p.exists():
        p = SUBSETS_ROOT / name_or_path
    if not (p / "annotations.jsonl").exists():
        sys.exit(f"{p}/annotations.jsonl not found")
    recs = load_jsonl(p / "annotations.jsonl")
    manifest_p = p.parent / "manifest.json"
    if manifest_p.exists():
        data_root = Path(
            json.loads(manifest_p.read_text(encoding="utf-8"))["data_root"]
        )
        if not data_root.is_absolute():
            data_root = (manifest_p.parent / data_root).resolve()
    elif data_root_arg:
        data_root = data_root_arg.resolve()
    else:
        data_root = p.resolve()  # lite etc.: Image is relative to this directory
    return p, recs, data_root


# ---------------------------------------------------------------- offline re-scoring


def rescore(records_path: Path, subset_dir: Path, sample_ids: set) -> list:
    """Re-score offline after a parser update (no API calls)."""
    src = {r["ID"]: r for r in load_jsonl(subset_dir / "annotations.jsonl")}
    out = []
    for r in load_jsonl(records_path):
        meta = src.get(r["id"], r)
        if r.get("raw_response") is None:
            out.append(r)
            continue
        if meta.get("grid_answer"):
            pred = parse_grid_cell(r["raw_response"])
            r.update(
                {
                    "parsed_answer": pred,
                    "parse_ok": pred is not None,
                    "score": {
                        "exact": int(pred == meta["grid_answer"]),
                        "pred_cell": pred,
                        "gt_cell": meta["grid_answer"],
                    },
                }
            )
        elif meta.get("Options"):
            letter = parse_letter(r["raw_response"], hi=chr(64 + len(meta["Options"])))
            val, _ = (None, None) if letter is None else mcq_native_value(meta, letter)
            pseudo = {
                "Task": meta["Task"],
                "Dataset": meta["Dataset"],
                "AnswerType": meta["AnswerType"],
                "Answer": meta["Answer"],
            }
            r.update(
                {
                    "parsed_letter": letter,
                    "parsed_answer": val,
                    "parse_ok": letter is not None,
                    "mcq_letter_correct": int(letter == meta["AnswerLetter"]),
                    "score": ev.score_item(pseudo, val) if val is not None else None,
                }
            )
        else:
            m = {
                "Task": meta["Task"],
                "Dataset": meta["Dataset"],
                "AnswerType": meta["AnswerType"],
                "Answer": meta["Answer"],
            }
            parsed = ev.parse_answer(m, r["raw_response"])
            r.update(
                {
                    "parsed_answer": parsed,
                    "parse_ok": parsed is not None,
                    "score": ev.score_item(m, parsed) if parsed is not None else None,
                }
            )
        r["parser_version"] = PARSER_VERSION
        out.append(r)
    with records_path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return [r for r in out if r["id"] in sample_ids]


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--subset",
        required=True,
        help="a derived/subsets name, or a dataset directory (lite/final)",
    )
    ap.add_argument("--vendor", default="dashscope", choices=sorted(VENDORS))
    ap.add_argument("--model", default=None, help="override the vendor's default model name")
    ap.add_argument(
        "--no-thinking", action="store_true", help="non-thinking mode (the main benchmark setting)"
    )
    ap.add_argument("--limit-per-task", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="override the data root (required without a manifest; optional for lite)",
    )
    ap.add_argument(
        "--rpm", type=int, default=None, help="global request-rate cap (per minute), for free-tier limits"
    )
    ap.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="maximum number of new items in this session (for daily quotas)",
    )
    ap.add_argument(
        "--run-tag",
        default=None,
        help="output file suffix (run1/run2/run3 for K repeat samples, so resuming does not merge them)",
    )
    ap.add_argument(
        "--elicit-confidence",
        action="store_true",
        help="single-turn confidence elicitation: add a CONFIDENCE: 0-100 line after the answer",
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    RATE["rpm"] = args.rpm
    CONF["on"] = args.elicit_confidence

    vendor = dict(VENDORS[args.vendor])
    vendor["_name"] = args.vendor
    model = args.model or vendor["model"]
    thinking = not args.no_thinking
    mode = "thinking" if thinking else "base"

    subset_dir, recs, data_root = load_target(args.subset, args.data_root)
    if args.limit_per_task:
        picked = []
        for t in ev.TASKS:
            picked += [r for r in recs if r["Task"] == t][: args.limit_per_task]
        recs = picked

    # one folder per model
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model)
    model_dir = args.out_dir / slug
    (model_dir / "records").mkdir(parents=True, exist_ok=True)
    (model_dir / "logs").mkdir(exist_ok=True)
    stem = f"{subset_dir.name}-{mode}" + (f"-{args.run_tag}" if args.run_tag else "")
    records_path = model_dir / "records" / f"{stem}.jsonl"
    summary_path = model_dir / f"summary_{stem}.json"
    report_path = model_dir / f"report_{stem}.md"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(
                model_dir / "logs" / f"run_{stem}_{datetime.now():%Y%m%d_%H%M%S}.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )
    sample_ids = {r["ID"] for r in recs}
    from collections import Counter

    log.info(
        "target %s: %d items %s | %s/%s | mode %s | data root %s",
        subset_dir.name,
        len(recs),
        dict(sorted(Counter(r["Task"] for r in recs).items())),
        args.vendor,
        model,
        mode,
        data_root,
    )

    # check that every image resolves
    n_img = n_txt = 0
    for r in recs:
        ip = resolve_image(subset_dir, data_root, r)
        if ip is None:
            n_txt += 1
            continue
        if not ip.exists():
            sys.exit(f"missing image: {r['ID']} -> {ip}")
        n_img += 1
    log.info("image check: %d with image / %d text only, all resolve", n_img, n_txt)

    if args.dry_run:
        log.info("dry run finished, no API calls made")
        return

    if args.rescore:
        records = rescore(records_path, subset_dir, sample_ids)
    else:
        # records with errors do not count as done and are retried on resume (free-tier daily quota, HTTP 429)
        done = (
            {r["id"] for r in load_jsonl(records_path) if not r.get("error")}
            if records_path.exists()
            else set()
        )
        todo = [r for r in recs if r["ID"] not in done]
        if args.max_items:
            todo = todo[: args.max_items]
        log.info("done %d, to run %d, records: %s", len(done), len(todo), records_path)
        from openai import OpenAI

        # max_retries=0: disable the client's own retries (they bypass the rpm throttle and cause bursts of 429s); retries go through the 5-attempt loop after rate_wait
        client = OpenAI(
            api_key=load_key(vendor),
            base_url=vendor["base_url"],
            timeout=180,
            max_retries=0,
        )
        t0 = time.time()
        n_done = 0
        with (
            ThreadPoolExecutor(max_workers=WORKERS) as pool,
            records_path.open("a", encoding="utf-8") as fout,
        ):
            futs = {
                pool.submit(
                    run_one, client, vendor, model, r, subset_dir, data_root, thinking
                ): r
                for r in todo
            }
            for fut in as_completed(futs):
                rec_out = fut.result()
                fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                if rec_out.get("error"):
                    log.info(
                        "[%d/%d] %s ✗ %s",
                        n_done,
                        len(todo),
                        rec_out["id"],
                        rec_out["error"][:100],
                    )
                elif n_done % 50 == 0 or n_done == len(todo):
                    log.info(
                        "[%d/%d] progress %.0f%% | elapsed %.1f min",
                        n_done,
                        len(todo),
                        100 * n_done / max(len(todo), 1),
                        (time.time() - t0) / 60,
                    )
        log.info("requests finished in %.1f min", (time.time() - t0) / 60)
        records = [r for r in load_jsonl(records_path) if r["id"] in sample_ids]

    summary = summarize(records, model)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        f"# v3 evaluation report: {subset_dir.name} × {model} ({mode})",
        "",
        f"- total: {summary['total']} | parse failures: {summary['n_parse_fail']} | API failures: {summary['n_api_error']} | truncated: {summary['n_truncated']}",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("summary -> %s", summary_path)


if __name__ == "__main__":
    main()
