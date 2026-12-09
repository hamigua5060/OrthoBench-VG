#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG T1-T6 evaluation: Qwen3-VL-Flash (Alibaba Cloud DashScope, OpenAI-compatible mode)

Usage:
  python eval_qwen3vl.py --limit-per-task 2          # small trial run
  python eval_qwen3vl.py --limit-per-task 50         # all 300 items (finished items are skipped)

Outputs (under out_dir):
  sample_ids.json        IDs sampled with the fixed seed
  records/*.jsonl        per-item records: question / GT / raw model reply / parsed answer / score / latency / tokens
  summary.json           machine-readable summary
  report.md              human-readable report
  run_*.log              run logs
"""
import argparse
import base64
import json
import logging
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import paths

from openai import OpenAI

ROOT = paths.LEGACY_DATA / "OrthoBench-VG-unified"  # v1 data set; the v3 pipeline uses eval_v3.py and the data_root of derived/subsets/manifest.json
SEED = 20260817
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]
MAX_ATTEMPTS = 5
WORKERS = 12

# API key: environment variable first, then api_key.local.txt in this folder (never commit or share it)
_KEY_FILE = Path(__file__).parent / "api_key.local.txt"
API_KEY = os.environ.get("DASHSCOPE_API_KEY") or (_KEY_FILE.read_text(encoding="utf-8").strip() if _KEY_FILE.exists() else "")

BASE_URL = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
MODEL = os.environ.get("QWEN_MODEL", "qwen3-vl-flash")  # set to the local model name when self-hosting

# run settings for thinking mode (full-run definition)
RUN_PARAMS = {
    "enable_thinking": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 8192,
    "seed": SEED,
}
PARSER_VERSION = "v3"  # v3: answer marker first + conclusion sentence + grade matched across words; v2: taken from the conclusion; v1: first occurrence

log = logging.getLogger("eval")

# ---------------------------------------------------------------- sampling

def load_and_sample(limit_per_task: int) -> list[dict]:
    """Shuffle each task with the fixed seed and take the first N. T5 is stratified by answer_type (count items get a ≥30% quota);
    prefixes stay stable within strata, so a small trial sample is a subset of the full sample."""
    by_task = {t: [] for t in TASKS}
    with open(ROOT / "annotations.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_task[r["Task"]].append(r)
    sample = []
    for t in TASKS:
        rows = by_task[t]
        random.Random(SEED).shuffle(rows)  # each task is shuffled separately; the prefix is stable when limit changes
        if t == "T5":
            cnt_quota = max(1, round(limit_per_task * 0.3))
            lvl_quota = limit_per_task - cnt_quota
            cnt_rows = [r for r in rows if r["AnswerType"] == "integer"]
            lvl_rows = [r for r in rows if r["AnswerType"] != "integer"]
            sample.extend(cnt_rows[:cnt_quota])
            sample.extend(lvl_rows[:lvl_quota])
        else:
            sample.extend(rows[:limit_per_task])
    return sample


# ---------------------------------------------------------------- answer parsing

def _from_answer_mark(value_pat: str, text: str):
    """Match value_pat within 80 characters after the last "answer..." marker (models usually put the conclusion there)."""
    hits = []
    for m in re.finditer(r"answers?\b[^\n]{0,80}", text, re.I):
        v = re.search(value_pat, m.group(0), re.I)
        if v:
            hits.append(v.group(1) if v.groups() else v.group(0))
    return hits[-1] if hits else None


def _last_verdict_sentence(label_pat: str, text: str):
    """Find the last sentence that contains a label and take its first occurrence (fallback helper, currently unused)."""
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    for s in reversed(sents):
        m = re.search(label_pat, s, re.I)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    return None


_ABN_MAP = {"abnormal": "abnormal", "abnormality": "abnormal",
            "normal": "normal", "normality": "normal"}


def parse_normal_abnormal(text: str):
    # decision chain: answer marker → bold conclusion → "therefore"-type conclusion (incl. abnormality word forms) → majority vote (ties: last)
    v = _from_answer_mark(r"\b(abnormal|abnormality|normal|normality)\b", text)
    if v:
        return _ABN_MAP[v.lower()]
    labels = [_ABN_MAP[w.lower()] for w in re.findall(r"\b(abnormal|abnormality|normal|normality)\b", text, re.I)]
    if not labels:
        return None
    if len(set(labels)) == 1:
        return labels[0]
    bold = re.findall(r"\*\*\s*(abnormal|normal)\s*\*\*", text, re.I)
    if bold:
        return bold[-1].lower()
    for s in reversed(re.split(r"(?<=[.!?])\s+|\n+", text)):
        m = re.search(r"\b(abnormal|abnormality|normal|normality)\b", s, re.I)
        if m and re.search(r"\b(therefore|thus|hence|conclusion|overall)\b", s, re.I):
            return _ABN_MAP[m.group(0).lower()]
    from collections import Counter
    c = Counter(labels)
    winners = [l for l, n in c.items() if n == max(c.values())]
    if len(winners) == 1:
        return winners[0]
    for l in reversed(labels):
        if l in winners:
            return l


def parse_boxes(text: str):
    t = text.strip()
    # strip ```json code fences
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t.strip(), flags=re.M).strip()
    boxes = []
    v = None
    try:
        v = json.loads(t)
    except Exception:
        m = re.search(r"[\[{][\s\S]*[\]}]", t)
        if m:
            try:
                v = json.loads(m.group(0))
            except Exception:
                v = None

    def _collect(x):
        if isinstance(x, (list, tuple)):
            for item in x:
                _collect(item)
        elif isinstance(x, dict):
            for key in ("bbox_2d", "bbox", "box", "coordinates"):
                if isinstance(x.get(key), (list, tuple)) and len(x[key]) >= 4:
                    try:
                        boxes.append([float(n) for n in x[key][:4]])
                    except (TypeError, ValueError):
                        pass
        elif isinstance(x, (list, tuple)) and len(x) >= 4 and all(isinstance(n, (int, float)) for n in x[:4]):
            boxes.append([float(n) for n in x[:4]])

    if v is not None:
        _collect(v)
    if not boxes:
        for m in re.finditer(
            r"\[\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3})\s*\]", t
        ):
            boxes.append([float(x) for x in m.group(1).split(",")])
    if not boxes:
        for m in re.finditer(r'"(?:bbox_2d|bbox|box)"\s*:\s*\[([^\]]*?)\]', t):
            nums = [float(x) for x in m.group(1).split(",")]
            if len(nums) >= 4:
                boxes.append(nums[:4])
    if not boxes:
        return []
    # coordinate normalisation: 0-1 fractions → ×512; otherwise the Qwen 0-1000 convention is assumed
    # (98%/86% of T2 replies contain coordinates >512, which rules out absolute pixels)
    mx = max(max(b) for b in boxes)
    if mx <= 1.5:
        boxes = [[c * 512 for c in b] for b in boxes]
    else:
        boxes = [[c * 512 / 1000 for c in b] for b in boxes]
    boxes = [[min(max(c, 0.0), 512.0) for c in b] for b in boxes]
    boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    return boxes


AO_PATTERNS = [
    # GRAZPEDWRI paediatric AO codes, always with /severity: 22r-D/2.1, 23u-E/7, 22-D/1
    re.compile(r"\d{2}[ru]?-[a-z]/\d(?:\.\d)?", re.I),
    re.compile(r"\d{2}\.?b\(\.?[a-c]\)", re.I),       # 72B(b), 72B.(b)
    re.compile(r"\d{2,3}\.\d(?:\.\d)?[a-c]\b", re.I),  # 76.2.A, 77.1.1A
]


# normalise typos in the source labels (missing slash / truncated severity); PCCF severities are always of the form N.N
_CODE_TYPO_MAP = {
    "23u-e7": "23u-e/7", "23u/e/7": "23u-e/7", "23r-m3.1": "23r-m/3.1",
    "23u-m/2": "23u-m/2.1", "22r-d/1": "22r-d/1.1",
}


def norm_code(c: str) -> str:
    c = c.strip().lower().replace(" ", "")
    c = c.replace(".(", "(")
    c = c.rstrip(".")
    return _CODE_TYPO_MAP.get(c, c)


def gt_ao_codes(gt: str):
    """Parse GT codes (with typo normalisation). A code without a bone letter (e.g. 23-M/3.1) means "bone not specified"
    and is treated as a wildcard when scoring (matches the r or u variant); it is not expanded here."""
    return [norm_code(x) for x in re.split(r"[;,]", gt) if norm_code(x)]


def parse_ao_codes(text: str):
    out, seen = [], set()
    for pat in AO_PATTERNS:
        for m in pat.finditer(text):
            c = norm_code(m.group(0))
            if c and c not in seen:
                seen.add(c)
                out.append(c)
    return out


def parse_grade(text: str, hi: int = 4):
    # strict answer marker (followed by : or = with the number within 15 characters) → last non-negated "grade (≤30 words) is/:=as/to N" after removing lists → fallback: last non-negated candidate
    ms = re.findall(r"answers?\s*[:=]\s*[^\n]{0,15}?\b([0-%d])\b(?!\.?\d)(?!-)" % hi, text, re.I)
    if ms:
        return int(ms[-1])
    prose = _strip_list_lines(text)
    combined = (r"grade[^.\n]{0,30}?(?:is|:|=|as|to)\s*\**\s*([0-%d])\b"
                r"|grade\s*(?:is|:|=|as|to)?\s*\**\s*([0-%d])\b") % (hi, hi)

    def _negated(prefix: str) -> bool:
        return bool(re.search(r"\b(?:not|n't|never|ruled out|exclude[sd]?|rather than|less than)\b[^.\n]{0,70}$",
                              prefix, re.I))

    hits = []
    for m in re.finditer(combined, prose, re.I):
        if not _negated(prose[max(0, m.start() - 80):m.start()]):
            hits.append(m)
    if hits:
        return int(next(g for g in hits[-1].groups() if g is not None))
    cands = [c for m in re.finditer(r"(?<![-\d])([0-%d])(?!\.?\d)(?!-)" % hi, prose)
             if not _negated(prose[max(0, m.start() - 40):m.start()])
             for c in [m.group(1)]]
    return int(cands[-1]) if cands else None


def _strip_list_lines(text: str) -> str:
    """Remove numbered / bulleted list lines (explanatory enumerations) and keep prose paragraphs."""
    return "\n".join(ln for ln in text.splitlines()
                     if not re.match(r"\s*(?:\d{1,2}[.)]|[-*•▪]|\(?[a-z][).])\s", ln))


_NUMWORD = {w: i for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split(), 1)}


def parse_count(text: str):
    # v3.2: (1) a sentence-final period no longer blocks number extraction (the old (?![\d.]) rejected "The answer is 5.") (2) English number words are supported
    # decision chain: answer marker → number word → last "N vertebrae" (digit or word) after removing lists → last standalone number / number word
    v = _from_answer_mark(r"(\d{1,2})(?!\d|\.\d)", text)
    if v is not None:
        return int(v)
    w = _from_answer_mark(r"\b(" + "|".join(_NUMWORD) + r")\b", text)
    if w is not None and w.lower() in _NUMWORD:
        return _NUMWORD[w.lower()]
    prose = _strip_list_lines(text)
    ms = re.findall(r"(\d{1,2})(?!\d|\.\d)\s*vertebrae?\b", prose, re.I)
    if ms:
        return int(ms[-1])
    ms = re.findall(r"\b(" + "|".join(_NUMWORD) + r")\s+vertebrae?\b", prose, re.I)
    if ms:
        return _NUMWORD[ms[-1].lower()]
    ms = re.findall(r"(?<![\d.])(\d{1,2})(?!\d|\.\d)", prose)
    if ms:
        return int(ms[-1])
    ms = re.findall(r"\b(" + "|".join(_NUMWORD) + r")\b", prose, re.I)
    return _NUMWORD[ms[-1].lower()] if ms else None


def parse_level(text: str):
    # answer marker → last occurrence after removing lists (the conclusion)
    v = _from_answer_mark(r"\b([CTLS]\s*-?\s*\d{1,2})\b", text)
    if v:
        m = re.match(r"([CTLS])\s*-?\s*(\d{1,2})$", v.strip(), re.I)
        if m:
            return f"{m.group(1).upper()}{int(m.group(2))}"
    ms = re.findall(r"\b([CTLSctls])\s*-?\s*(\d{1,2})\b", _strip_list_lines(text))
    return f"{ms[-1][0].upper()}{int(ms[-1][1])}" if ms else None


def parse_months(text: str):
    # prefer numbers with a unit (last occurrence, usually the conclusion)
    combo = re.findall(r"(\d+(?:\.\d+)?)\s*years?\s*,?\s*(?:and\s*)?(\d{1,2})\s*months?\b", text, re.I)
    if combo:
        return float(combo[-1][0]) * 12 + float(combo[-1][1])
    ms = re.findall(r"(\d+(?:\.\d+)?)\s*months?\b", text, re.I)
    if ms:
        return float(ms[-1])
    ms = re.findall(r"(\d+(?:\.\d+)?)\s*years?\b", text, re.I)
    if ms:
        return float(ms[-1]) * 12
    ms = re.findall(r"\d+(?:\.\d+)?", text)
    return float(ms[-1]) if ms else None


def parse_answer(rec: dict, text: str):
    t = rec["Task"]
    if t == "T1":
        return parse_normal_abnormal(text)
    if t == "T2":
        return parse_boxes(text)
    if t == "T3":
        return parse_ao_codes(text)
    if t == "T4":
        hi = 3 if rec["Dataset"] == "VerSe-Genant" else 4
        return parse_grade(text, hi)
    if t == "T5":
        return parse_count(text) if rec["AnswerType"] == "integer" else parse_level(text)
    if t == "T6":
        return parse_months(text)
    return None


# ---------------------------------------------------------------- scoring

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def score_item(rec: dict, parsed) -> dict | None:
    t = rec["Task"]
    gt = rec["Answer"]
    if t == "T1":
        return {"exact": int(parsed == gt), "pred_label": parsed, "gt_label": gt}
    if t == "T2":
        gt_boxes = gt["boxes"]
        pairs = []
        for i, g in enumerate(gt_boxes):
            for j, p in enumerate(parsed):
                v = iou(g, p)
                if v > 0:
                    pairs.append((v, i, j))
        pairs.sort(reverse=True)
        ug, up, matched = set(), set(), []
        for v, i, j in pairs:
            if i in ug or j in up:
                continue
            ug.add(i)
            up.add(j)
            matched.append(round(v, 4))  # IoU of every greedy match; thresholds are applied in the summary
        tp = sum(1 for v in matched if v >= 0.5)
        fp = len(parsed) - tp
        fn = len(gt_boxes) - tp
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec_ = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
        return {
            "tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4),
            "exact": int(tp == len(gt_boxes) and fp == 0 and len(gt_boxes) > 0),
            "matched_ious": matched,
            "n_gt": len(gt_boxes), "n_pred": len(parsed),
        }
    if t == "T3":
        g, p = gt_ao_codes(gt), list(dict.fromkeys(parsed or []))
        preds = list(p)
        tp = 0
        for gc in g:
            m = re.match(r"^(\d{2})-([a-z]/.+)$", gc)
            cands = [f"{m.group(1)}r-{m.group(2)}", f"{m.group(1)}u-{m.group(2)}"] if m else [gc]
            hit = next((c for c in cands if c in preds), None)
            if hit:
                preds.remove(hit)
                tp += 1
        fp = len(preds)
        fn = len(g) - tp
        prec = tp / (tp + fp) if tp + fp else (1.0 if not g else 0.0)
        reca = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * prec * reca / (prec + reca) if prec + reca else (1.0 if not g and not p else 0.0)
        return {
            "exact_set": int(tp == len(g) and fp == 0 and len(g) > 0),
            "f1": round(f1, 4),
            "precision": round(prec, 4), "recall": round(reca, 4),
            "gt_codes": g, "pred_codes": p,
        }
    if t == "T4":
        if parsed is None or gt is None:
            return None
        return {"exact": int(parsed == int(gt)), "abs_err": abs(parsed - int(gt))}
    if t == "T5":
        if rec["AnswerType"] == "integer":
            if parsed is None:
                return None
            return {"exact": int(parsed == int(gt)), "abs_err": abs(parsed - int(gt))}
        return {"exact": int(parsed == str(gt)), "pred_level": parsed, "gt_level": gt}
    if t == "T6":
        if parsed is None:
            return None
        err = abs(parsed - float(gt))
        return {"abs_err": round(err, 2), "within_6": int(err <= 6), "within_12": int(err <= 12)}
    return None


# ---------------------------------------------------------------- API calls

def make_client() -> OpenAI:
    if not API_KEY:  # the key is required only for real API calls; import and --help work without it
        sys.exit("No API key found: set DASHSCOPE_API_KEY or create api_key.local.txt")
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=180)


def call_model(client: OpenAI, question: str, img_b64: str):
    last = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": question},
                    ],
                }],
                temperature=RUN_PARAMS["temperature"],
                top_p=RUN_PARAMS["top_p"],
                max_tokens=RUN_PARAMS["max_tokens"],
                seed=RUN_PARAMS["seed"],
                extra_body={"enable_thinking": RUN_PARAMS["enable_thinking"]},
            )
            content = resp.choices[0].message.content or ""
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
            return content, usage, round(time.time() - t0, 2), attempt, resp.choices[0].finish_reason
        except Exception as e:  # noqa: BLE001 retry on any network failure
            last = e
            if attempt < MAX_ATTEMPTS:
                wait = min(2 ** attempt * 2, 30)
                log.warning("API failure (%s), retry %d, waiting %ds: %s", type(e).__name__, attempt, wait, str(e)[:150])
                time.sleep(wait)
    raise last


def run_one(client: OpenAI, rec: dict) -> dict:
    img_path = ROOT / rec["Image"]
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    out = {
        "id": rec["ID"], "task": rec["Task"], "task_name": rec["TaskName"],
        "dataset": rec["Dataset"], "image": rec["Image"], "question": rec["Question"],
        "answer_type": rec["AnswerType"], "gt_answer": rec["Answer"], "model": MODEL,
        "run_params": dict(RUN_PARAMS), "parser_version": PARSER_VERSION,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        content, usage, latency, attempts, finish = call_model(client, rec["Question"], b64)
        parsed = parse_answer(rec, content)
        out.update({
            "raw_response": content,
            "parsed_answer": parsed,
            "score": score_item(rec, parsed) if parsed is not None else None,
            "parse_ok": parsed is not None,
            "finish_reason": finish,
            "latency_s": latency, "attempts": attempts, **{"usage_" + k: v for k, v in usage.items()},
        })
    except Exception as e:  # noqa: BLE001
        out.update({"raw_response": None, "parsed_answer": None, "score": None,
                    "parse_ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
    return out


# ---------------------------------------------------------------- summary

def mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def quadratic_weighted_kappa(pairs):
    """Quadratic weighted kappa (ordinal grades; the T4 metric). pairs=[(gt,pred)]"""
    n = len(pairs)
    if n == 0:
        return None
    labels = sorted({v for p in pairs for v in p})
    k = max(labels) + 1
    obs = [[0] * k for _ in range(k)]
    for g, p in pairs:
        obs[g][p] += 1
    gt_hist = [sum(obs[i]) for i in range(k)]
    pr_hist = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / max(k - 1, 1) ** 2
            num += w * obs[i][j] / n
            den += w * gt_hist[i] * pr_hist[j] / (n * n)
    return round(1 - num / den, 4) if den else None


def macro_f1(pairs):
    """Multi-class macro-F1 (used for T1/T3). pairs=[(gt,pred)] with any hashable labels."""
    from collections import Counter
    if not pairs:
        return None
    classes = sorted({v for p in pairs for v in p})
    f1s = []
    for c in classes:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def aggregate(records: list[dict]) -> dict:
    summary = {
        "model": MODEL, "seed": SEED, "total": len(records),
        "run_params": records[0].get("run_params", {}) if records else dict(RUN_PARAMS),
        "parser_version": records[0].get("parser_version") if records else PARSER_VERSION,
        "total_prompt_tokens": sum(r.get("usage_prompt_tokens") or 0 for r in records),
        "total_completion_tokens": sum(r.get("usage_completion_tokens") or 0 for r in records),
        "n_truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
        "tasks": {},
    }
    for t in TASKS:
        rs = [r for r in records if r["task"] == t]
        ok = [r for r in rs if r.get("score") is not None]
        s = {
            "n": len(rs), "n_scored": len(ok),
            "n_api_error": sum(1 for r in rs if r.get("error")),
            "n_parse_fail": sum(1 for r in rs if not r.get("error") and not r.get("parse_ok")),
            "latency_s_mean": mean([r["latency_s"] for r in rs if r.get("latency_s")]),
            "completion_tokens_mean": mean([r["usage_completion_tokens"] for r in rs if r.get("usage_completion_tokens")]),
        }
        if t == "T1":
            s["accuracy"] = mean([r["score"]["exact"] for r in ok])
            s["macro_f1"] = macro_f1([(r["score"]["gt_label"], r["score"]["pred_label"]) for r in ok])
            conf = {}
            for r in ok:
                k = f"{r['score']['gt_label']}-{r['score']['pred_label']}"
                conf[k] = conf.get(k, 0) + 1
            s["confusion"] = conf
            # majority-class baseline
            from collections import Counter
            cnt = Counter(str(r["gt_answer"]) for r in rs)
            s["baseline_majority"] = round(max(cnt.values()) / len(rs), 4) if rs else None
        elif t == "T2":
            s["by_iou_threshold"] = {}
            for thr in (0.3, 0.5, 0.7):
                tp = sum(1 for r in ok for v in r["score"]["matched_ious"] if v >= thr)
                n_pred = sum(r["score"]["n_pred"] for r in ok)
                n_gt = sum(r["score"]["n_gt"] for r in ok)
                fp, fn = n_pred - tp, n_gt - tp
                prec = round(tp / (tp + fp), 4) if tp + fp else (1.0 if n_pred == 0 and n_gt == 0 else 0.0)
                reca = round(tp / (tp + fn), 4) if tp + fn else (1.0 if n_gt == 0 else 0.0)
                f1 = round(2 * prec * reca / (prec + reca), 4) if prec + reca else (1.0 if n_gt == 0 and n_pred == 0 else 0.0)
                s["by_iou_threshold"][str(thr)] = {"micro_precision": prec, "micro_recall": reca, "micro_f1": f1,
                                                   "tp": tp, "fp": fp, "fn": fn}
            s["micro_precision"] = s["by_iou_threshold"]["0.5"]["micro_precision"]
            s["micro_recall"] = s["by_iou_threshold"]["0.5"]["micro_recall"]
            s["micro_f1"] = s["by_iou_threshold"]["0.5"]["micro_f1"]
            s["n_gt_boxes"] = sum(r["score"]["n_gt"] for r in ok)
            s["n_pred_boxes"] = sum(r["score"]["n_pred"] for r in ok)
            ious = [v for r in ok for v in r["score"]["matched_ious"]]
            s["matched_iou_mean"] = mean(ious)
            s["image_f1_mean"] = mean([r["score"]["f1"] for r in ok])
            s["exact_match_rate"] = mean([r["score"]["exact"] for r in ok])
        elif t == "T3":
            s["exact_set_accuracy"] = mean([r["score"]["exact_set"] for r in ok])
            s["f1_mean"] = mean([r["score"]["f1"] for r in ok])
            s["precision_mean"] = mean([r["score"]["precision"] for r in ok])
            s["recall_mean"] = mean([r["score"]["recall"] for r in ok])
            # per-code micro/macro-F1 (T3 code-level metrics)
            from collections import Counter
            cc = Counter()
            for r in ok:
                g, p = set(r["score"]["gt_codes"]), set(r["score"]["pred_codes"])
                for c in g | p:
                    cc[(c, c in g, c in p)] += 1
            codes = {c for c, _, _ in cc}
            f1s = []
            tp_all = fp_all = fn_all = 0
            for c in codes:
                tp = sum(n for (_, i, j), n in cc.items() if _ == c and i and j)
                fp = sum(n for (_, i, j), n in cc.items() if _ == c and j and not i)
                fn = sum(n for (_, i, j), n in cc.items() if _ == c and i and not j)
                tp_all += tp; fp_all += fp; fn_all += fn
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
            s["micro_f1_over_codes"] = round(2 * tp_all / (2 * tp_all + fp_all + fn_all), 4) if tp_all + fp_all + fn_all else None
            s["macro_f1_over_codes"] = round(sum(f1s) / len(f1s), 4) if f1s else None
        elif t == "T4":
            s["accuracy"] = mean([r["score"]["exact"] for r in ok])
            s["mae"] = mean([r["score"]["abs_err"] for r in ok])
            s["qwk"] = quadratic_weighted_kappa([(int(r["gt_answer"]), int(r["parsed_answer"])) for r in ok])
            from collections import Counter
            cnt = Counter(str(r["gt_answer"]) for r in rs)
            s["baseline_majority"] = round(max(cnt.values()) / len(rs), 4) if rs else None
            s["by_dataset"] = {}
            for ds in sorted({r["dataset"] for r in ok}):
                sub = [r["score"] for r in ok if r["dataset"] == ds]
                cnt_ds = Counter(str(r["gt_answer"]) for r in rs if r["dataset"] == ds)
                s["by_dataset"][ds] = {"n": len(sub), "accuracy": mean([x["exact"] for x in sub]), "mae": mean([x["abs_err"] for x in sub]),
                                       "baseline_majority": round(max(cnt_ds.values()) / sum(cnt_ds.values()), 4)}
        elif t == "T5":
            for sub_t, key in (("integer", "count"), ("classification", "level")):
                sub = [r for r in ok if r["answer_type"] == sub_t]
                d = {"n": len(sub)}
                if sub_t == "integer":
                    d.update({"accuracy": mean([r["score"]["exact"] for r in sub]), "mae": mean([r["score"]["abs_err"] for r in sub])})
                else:
                    d.update({"accuracy": mean([r["score"]["exact"] for r in sub])})
                s[key] = d
        elif t == "T6":
            s["mae_months"] = mean([r["score"]["abs_err"] for r in ok])
            s["within_6mo"] = mean([r["score"]["within_6"] for r in ok])
            s["within_12mo"] = mean([r["score"]["within_12"] for r in ok])
            # mean-predictor baseline: always answer the sample's GT mean
            gts = [float(r["gt_answer"]) for r in rs]
            if gts:
                mu = sum(gts) / len(gts)
                s["baseline_mae_mean_predictor"] = round(sum(abs(g - mu) for g in gts) / len(gts), 2)
        summary["tasks"][t] = s
    return summary


def write_report(summary: dict, records: list[dict], out: Path):
    t = summary["tasks"]
    lines = [
        "# Qwen3-VL-Flash × OrthoBench-VG evaluation report",
        "",
        f"- Model: `{summary['model']}` (DashScope compatible mode), thinking: {summary['run_params'].get('enable_thinking')}",
        f"- Run parameters: {json.dumps(summary['run_params'], ensure_ascii=False)}",
        f"- Parser version: {summary.get('parser_version')}",
        f"- Sampling: random per task with fixed seed {summary['seed']} (T5 stratified count:level = 3:7), {summary['total']} items in total",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Tokens: input {summary.get('total_prompt_tokens', 0):,} / output {summary.get('total_completion_tokens', 0):,}; truncated {summary.get('n_truncated', 0)}",
        "",
        "## Overview",
        "",
        "| Task | Name | n | Metric | Value |",
        "|---|---|---|---|---|",
    ]
    rows = [
        ("T1", "Abnormality detection", "accuracy"),
        ("T2", "Fracture localisation", "micro_f1@0.5"),
        ("T3", "AO/OTA classification", "f1_mean / exact_set"),
        ("T4", "Degeneration grading", "accuracy / MAE"),
        ("T5", "Vertebra counting / level", "acc(count) / acc(level)"),
        ("T6", "Bone-age estimation", "MAE (months) / ±12 months"),
    ]
    for task, name, label in rows:
        s = t[task]
        if task == "T1":
            val = f"{s['accuracy']:.1%}"
        elif task == "T2":
            b = s["by_iou_threshold"]
            val = " / ".join(f"{b[str(thr)]['micro_f1']:.3f}" for thr in (0.3, 0.5, 0.7))
            label = "micro F1@IoU 0.3/0.5/0.7"
        elif task == "T3":
            val = f"{s['f1_mean']:.3f} / {s['exact_set_accuracy']:.1%}"
        elif task == "T4":
            val = f"{s['accuracy']:.1%} / {s['mae']:.2f}"
        elif task == "T5":
            def _pct(x):
                return f"{x:.1%}" if x is not None else "-"
            c, l = s["count"], s["level"]
            val = f"{_pct(c['accuracy'])}(n={c['n']}) / {_pct(l['accuracy'])}(n={l['n']})"
        else:
            val = f"{s['mae_months']:.1f} / {s['within_12mo']:.1%}"
        lines.append(f"| {task} | {name} | {s['n_scored']}/{s['n']} | {label} | {val} |")
    lines += ["", "## Notes on interpretation", "",
              "- **Scoring**: each item is scored by task type (see summary); for free-text replies the parser extracts the concluding value (its last occurrence), and the full raw reply is kept in records for checking.",
              "- **T2 coordinates**: the model outputs 0-1000 normalised coordinates (Qwen convention), converted to the 512×512 pixel canvas before scoring; details include IoU thresholds 0.3/0.5/0.7.",
              "- **T3 coding system**: GRAZPEDWRI-DX uses paediatric AO/OTA codes (e.g. 22r-D/2.1); without examples the model outputs adult AO codes (41-A2/43-A2.1) or Salter-Harris types that are not in the label vocabulary, so a score of 0 here mainly reflects a **coding-system mismatch**, not perception alone; add few-shot code examples to test perception.",
              "- **T4/T1 baselines**: majority-class baselines are in the task details; OAI-KL grades are near uniform (chance ≈20%), VerSe-Genant is mostly grade 0 (baseline ≈65%).",
              f"- **Truncation**: {summary.get('n_truncated', 0)} replies hit max_tokens and were truncated; they are scored on the value parsed so far.",
              "",
              "## Task details", ""]
    for task in TASKS:
        s = t[task]
        lines.append(f"### {task} (n_scored={s['n_scored']}, parse failures={s['n_parse_fail']}, API failures={s['n_api_error']}, mean latency={s['latency_s_mean']}s)")
        lines.append(f"```json\n{json.dumps(s, ensure_ascii=False, indent=2)}\n```")
        lines.append("")
    errs = [r for r in records if r.get("error")]
    if errs:
        lines.append("## Failed records")
        for r in errs:
            lines.append(f"- {r['id']}: {r['error'][:150]}")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main

def rescore_records(records_path: Path) -> list[dict]:
    """After a parser update, re-score the stored raw_response values with the current parser (no API calls)."""
    records = []
    with open(records_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("raw_response") is not None:
                rec_meta = {"Task": r["task"], "Dataset": r["dataset"], "AnswerType": r["answer_type"], "Answer": r["gt_answer"]}
                parsed = parse_answer(rec_meta, r["raw_response"])
                r["parsed_answer"] = parsed
                r["parse_ok"] = parsed is not None
                r["score"] = score_item(rec_meta, parsed) if parsed is not None else None
                r["parser_version"] = PARSER_VERSION
            records.append(r)
    with open(records_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-task", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    ap.add_argument("--records", type=Path, default=None, help="records file, default records/{model}-{run_name}.jsonl")
    ap.add_argument("--run-name", default="thinking", help="run condition name; sets the suffix of the records/summary/report files")
    ap.add_argument("--no-thinking", action="store_true", help="disable thinking for this run (base settings: temp=0, 3072 tokens)")
    ap.add_argument("--data-root", type=Path, default=None, help="dataset root (containing annotations.jsonl), default: the v1 unified set")
    ap.add_argument("--rescore", action="store_true", help="only re-score existing records with the current parser and rebuild the summary")
    args = ap.parse_args()

    if args.data_root:
        ROOT = args.data_root
    if args.no_thinking:
        RUN_PARAMS.update({"enable_thinking": False, "temperature": 0.0, "top_p": 1.0, "max_tokens": 8192})

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.records or (out_dir / "records" / f"{MODEL}-{args.run_name}.jsonl")
    summary_path = out_dir / ("summary.json" if args.run_name == "legacy" else f"summary_{args.run_name}.json")
    report_path = out_dir / ("report.md" if args.run_name == "legacy" else f"report_{args.run_name}.md")
    sample_path = out_dir / ("sample_ids.json" if args.run_name == "legacy" else f"sample_ids_{args.run_name}.json")
    records_path.parent.mkdir(parents=True, exist_ok=True)

    fh = logging.FileHandler(out_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    log.addHandler(sh)
    log.setLevel(logging.INFO)

    sample = load_and_sample(args.limit_per_task)
    if not args.rescore:
        sample_path.write_text(
            json.dumps({t: [r["ID"] for r in sample if r["Task"] == t] for t in TASKS}, indent=2),
            encoding="utf-8")

    if args.rescore:
        all_records = rescore_records(records_path)
        records = [r for r in all_records if r["id"] in {x["ID"] for x in sample}]
        log.info("re-scoring done: %d records, %d summarised", len(all_records), len(records))
    else:
        done = set()
        if records_path.exists():
            with open(records_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:
                        pass
        todo = [r for r in sample if r["ID"] not in done]
        log.info("sampled %d items (%d per task), done %d, to run %d, records: %s",
                 len(sample), args.limit_per_task, len(done), len(todo), records_path)

        client = make_client()
        n_ok = n_fail = 0
        t_start = time.time()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool, open(records_path, "a", encoding="utf-8") as fout:
            futs = {pool.submit(run_one, client, r): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec_out = fut.result()
                fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                fout.flush()
                if rec_out.get("error"):
                    n_fail += 1
                    log.info("[%d/%d] %s ✗ API error: %s", i, len(todo), rec_out["id"], rec_out["error"][:120])
                else:
                    n_ok += 1
                    sc = rec_out.get("score")
                    log.info("[%d/%d] %s ✓ %.1fs parse=%s score=%s", i, len(todo), rec_out["id"],
                             rec_out.get("latency_s", 0), rec_out["parse_ok"],
                             (json.dumps({k: v for k, v in sc.items() if k not in ("gt_codes", "pred_codes", "matched_ious")}, ensure_ascii=False) if sc else "None"))
        log.info("requests finished: ok %d, failed %d, total %.1f min", n_ok, n_fail, (time.time() - t_start) / 60)

        records = []
        with open(records_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r["id"] in {x["ID"] for x in sample}:
                    records.append(r)
    summary = aggregate(records)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(summary, records, report_path)
    log.info("summary written to %s and %s", summary_path, report_path)


if __name__ == "__main__":
    main()
