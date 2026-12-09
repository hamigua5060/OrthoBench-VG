#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrthoBench-VG v3 子集构造器（实验计划 v3 §2）。

从 OrthoBench-VG-lite 抽样生成 S0–S4 防捷径子集，全部确定性（seed 固定）：

  S0-main          主验证集 n=200/任务（T5 计数:层级=60:140）
  S1-occlude-lesion   T2 病灶遮挡（GT bbox 外扩5px，周边20px环带中值填充，σ=3羽化）
  S1-occlude-random   T2 随机位置对照（同尺寸、与全部GT框IoU=0，同样填充）
  S2-textonly      纯文本地板（Image=null，题干不变）
  S3-P1-paraphrase 题干改写（每任务3模板，按pair_id哈希确定性选取；长定义块保留）
  S3-P2-mcq        MCQ化对照（T1/T4/T5/T6，干扰项由GT邻域生成）
  S3-P3-context    无关上下文注入（题干前加1句固定句库）
  S4-grid          3×3网格锚定（T2主骨折格子，9选1）

每条记录新增字段：pair_id（原ID）、subset（子集标签）、image_root
（"source"=源数据根 / "subset"=子集目录 / "none"=无图）；
ID = "{pair_id}__{subset标签}"，保证跨子集逐条配对。

用法:
  python build_subsets_v3.py                       # 全部子集
  python build_subsets_v3.py --subsets S0-main,S2-textonly
  python build_subsets_v3.py --n-per-task 2 --out subsets_v3_smoke  # 试跑
"""
import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
import paths
DEFAULT_DATA_ROOT = paths.LITE
SEED = 42
SAMPLING_SEED = 20260817  # 与 eval_qwen3vl 抽样约定一致
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]


# ---------------------------------------------------------------- 工具

def stable_pick(pair_id: str, n: int) -> int:
    """pair_id 哈希确定性选择，避免维护随机状态。"""
    return int(hashlib.md5(pair_id.encode("utf-8")).hexdigest(), 16) % n


def shuffled(values: list, key: str) -> list:
    """按 key 派生种子的确定性洗牌。"""
    rng = random.Random(int(hashlib.md5(key.encode("utf-8")).hexdigest()[:12], 16))
    out = list(values)
    rng.shuffle(out)
    return out


def first_sentence_split(question: str):
    """拆出第一句（到第一个 ? 或换行）与剩余部分，长定义块原样保留。"""
    m = re.search(r"[?\n]", question)
    if not m:
        return question, ""
    cut = m.end() if question[m.start()] == "?" else m.start()
    return question[:cut].strip(), question[cut:].lstrip("\n")


# ---------------------------------------------------------------- 题干模板（S3-P1）

T1_PARA = [
    "Assess this radiograph and state whether musculoskeletal findings are absent or present. Reply with exactly one word: normal or abnormal.",
    "Review the X-ray and classify the study as normal or abnormal. Answer with a single word.",
    "As a screening read, decide if this radiograph is normal or abnormal (one word only).",
]
T2_PARA = [
    "Identify every fracture visible on this radiograph and return each as [x1, y1, x2, y2].",
    "Mark all fractures on this image with bounding boxes in [x1, y1, x2, y2] format.",
    "Locate each visible fracture and output its bounding box [x1, y1, x2, y2].",
]
T3_PARA = [
    "Classify the fracture shown in this pediatric wrist radiograph using the AO/OTA scheme below.",
    "Assign the AO/OTA fracture classification for this pediatric wrist radiograph according to the scheme below.",
    "Determine the AO/OTA code of the fracture in this pediatric wrist radiograph, using the scheme below.",
]
T4_OAI_PARA = [
    "Assign the Kellgren-Lawrence osteoarthritis grade (0-4) to this knee radiograph.",
    "Rate the osteoarthritis severity of this knee X-ray on the KL scale (0-4).",
    "Which KL grade (0, 1, 2, 3, or 4) best fits this knee radiograph?",
]
T4_GEN_ORD_PARA = "Assign the Genant compression-fracture grade (0-3) to vertebra number {n} counting from the {direction} of this view."
T4_GEN_NAMED_PARA = "Assign the Genant compression-fracture grade (0-3) to vertebra {level} in this view."
T5_COUNT_PARA = [
    "Count every vertebra that is at least partially visible in this sagittal CT slice.",
    "Including partially visible ones, how many vertebrae appear in this sagittal CT view?",
    "Give the number of vertebrae visible (even partially) on this sagittal CT image.",
]
T5_HIGH_PARA = [
    "Identify the most cranial (superior-most) segmented vertebra visible in this sagittal CT view.",
    "Which segmented vertebral level appears most cranially in this sagittal CT view?",
    "Name the highest segmented vertebra visible in this sagittal CT slice.",
]
T5_LOW_PARA = [
    "Identify the most caudal (inferior-most) segmented vertebra visible in this sagittal CT view.",
    "Which segmented vertebral level appears most caudally in this sagittal CT view?",
    "Name the lowest segmented vertebra visible in this sagittal CT slice.",
]
T5_ORD_PARA = [
    "Counting segmented vertebrae from the cranial end downward, which vertebral level is number {n}?",
    "From cranial to caudal, name segmented vertebral level number {n}.",
    "Among segmented vertebrae ordered cranial-to-caudal, what level is number {n}?",
]
T6_PARA = [
    "{sex_prefix} Estimate the bone age in months from this hand radiograph.",
    "{sex_prefix} What is the skeletal bone age in months?",
    "{sex_prefix} Provide the bone age in months.",
]
P3_CONTEXT = [
    "This study was acquired at an outpatient imaging center.",
    "Clinical indication: routine follow-up assessment.",
    "The technologist confirmed adequate positioning and exposure.",
    "No prior imaging is available for comparison.",
    "The patient was referred by a general practitioner.",
]


def paraphrase(rec: dict) -> str:
    q, tail = first_sentence_split(rec["Question"])
    t, variant = rec["Task"], rec["Metadata"].get("variant", "original")
    if t == "T1":
        new = T1_PARA[stable_pick(rec["pair_id"], len(T1_PARA))]
    elif t == "T2":
        new = T2_PARA[stable_pick(rec["pair_id"], len(T2_PARA))]
    elif t == "T3":
        new = T3_PARA[stable_pick(rec["pair_id"], len(T3_PARA))]
    elif t == "T4":
        if rec["Dataset"] == "VerSe-Genant":
            m = re.search(r"of the (\d+)(?:st|nd|rd|th) vertebra from the (bottom|top)", q)
            if m:
                new = T4_GEN_ORD_PARA.format(n=m.group(1), direction=m.group(2))
            else:
                m2 = re.search(r"of vertebra ([A-Za-z]\d+)", q)
                new = T4_GEN_NAMED_PARA.format(level=m2.group(1)) if m2 else q
        else:
            new = T4_OAI_PARA[stable_pick(rec["pair_id"], len(T4_OAI_PARA))]
    elif t == "T5":
        if variant == "visible":
            new = T5_COUNT_PARA[stable_pick(rec["pair_id"], len(T5_COUNT_PARA))]
        else:
            m = re.search(r"what vertebral level is number (\d+)", q, re.I)
            if m:  # ordinal
                new = T5_ORD_PARA[stable_pick(rec["pair_id"], len(T5_ORD_PARA))].format(n=m.group(1))
            elif re.search(r"cranial", q, re.I):
                new = T5_HIGH_PARA[stable_pick(rec["pair_id"], len(T5_HIGH_PARA))]
            else:
                new = T5_LOW_PARA[stable_pick(rec["pair_id"], len(T5_LOW_PARA))]
    elif t == "T6":
        m = re.match(r"The patient is (?:fe)?male\.", q)
        sex_prefix = m.group(0) + " " if m else ""
        new = T6_PARA[stable_pick(rec["pair_id"], len(T6_PARA))].format(sex_prefix=sex_prefix)
    else:
        new = q
    return new + ("\n\n" + tail if tail else "")


# ---------------------------------------------------------------- MCQ（S3-P2）

def level_neighbors(level: str, k: int = 3) -> list:
    """同区邻椎：letter num±1,±2 …（num≥1），不足时从相邻区补。"""
    letter, num = level[0].upper(), int(level[1:])
    out = []
    for d in (1, -1, 2, -2, 3, -3):
        n = num + d
        if n >= 1:
            out.append(f"{letter}{n}")
        if len(out) >= k:
            break
    i = "CTLS".index(letter)
    for dl in (1, -1, 2, -2):
        if len(out) >= k:
            break
        j = (i + dl) % 4
        for n in (num, max(num - 1, 1), num + 1):
            cand = f"{'CTLS'[j]}{n}"
            if cand not in out:
                out.append(cand)
            if len(out) >= k:
                break
    return out[:k]


def band_center_months(b: int) -> int:
    return b * 24 + 12


def make_mcq(rec: dict):
    """返回 (mcq_question, options, answer_letter, value_map)；options=[{'letter','value','display'}]"""
    t, gt = rec["Task"], rec["Answer"]
    if t == "T1":
        vals = ["normal", "abnormal"]
        displays = vals
    elif t == "T4":
        hi = 3 if rec["Dataset"] == "VerSe-Genant" else 4
        gt = int(gt)
        vals = [gt] + [g for g in range(hi + 1) if g != gt][:3]
        displays = [str(v) for v in vals]
    elif t == "T5" and rec["AnswerType"] == "integer":
        gt = int(gt)
        cands = []
        for d in (0, -1, 1, -2, 2, 3, -3):
            v = gt + d
            if v >= 1 and v not in cands:
                cands.append(v)
            if len(cands) >= 4:
                break
        vals = cands
        displays = [str(v) for v in vals]
    elif t == "T5":
        vals = [str(gt)] + level_neighbors(str(gt))
        displays = vals
    elif t == "T6":
        gt = float(gt)
        band = int(gt // 24)
        bands = [band]
        for d in (1, -1, 2, -2, 3):
            b = band + d
            if b >= 0 and b not in bands:
                bands.append(b)
            if len(bands) >= 4:
                break
        vals = bands  # 值=档位索引，display=档位描述，映射值=档中心月龄
        displays = [f"{b * 24}–{b * 24 + 23} months" for b in bands]
    else:
        return None

    order = shuffled(range(len(vals)), rec["ID"] + "mcq")
    letters = [chr(65 + i) for i in range(len(vals))]
    options = [{"letter": letters[i], "value": vals[j], "display": displays[j]} for i, j in enumerate(order)]

    if t == "T6":
        answer_letter = next(o["letter"] for o in options if o["value"] == int(gt // 24))
    else:
        gt_key = str(gt) if t in ("T5",) and rec["AnswerType"] != "integer" else gt
        answer_letter = next(o["letter"] for o in options if str(o["value"]) == str(gt_key))

    head, tail = first_sentence_split(rec["Question"])
    opt_lines = "\n".join(f"{o['letter']}. {o['display']}" for o in options)
    q = f"{head}\nOptions:\n{opt_lines}\nAnswer with the option letter only."
    if tail:
        q = f"{head}\n\n{tail}\n\nOptions:\n{opt_lines}\nAnswer with the option letter only."
    return q, options, answer_letter


MCQ_ELIGIBLE = {"T1": True, "T4": True, "T5": True, "T6": True}


# ---------------------------------------------------------------- S1 遮挡

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def ring_median(img: Image.Image, box: tuple) -> int:
    """box 外扩 20px 环带像素中值（box 已含 +5px 外扩）。"""
    W, H = img.size
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    rx1, ry1, rx2, ry2 = _clamp(x1 - 20, 0, W - 1), _clamp(y1 - 20, 0, H - 1), _clamp(x2 + 20, 1, W), _clamp(y2 + 20, 1, H)
    region = img.crop((rx1, ry1, rx2, ry2))
    inner_w, inner_h = x2 - x1, y2 - y1
    vals = []
    px = region.load()
    for y in range(region.height):
        for x in range(region.width):
            if not (x1 - rx1 <= x < x1 - rx1 + inner_w and y1 - ry1 <= y < y1 - ry1 + inner_h):
                vals.append(px[x, y])
    if not vals:
        vals = list(img.getdata())
    vals = sorted(vals)
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) // 2


def occlude(img: Image.Image, boxes: list) -> Image.Image:
    """周边中值填充 + σ=3 羽化。boxes 为 512 画布 xyxy。"""
    W, H = img.size
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = _clamp(int(round(x1)), 0, W - 1), _clamp(int(round(y1)), 0, H - 1)
        x2, y2 = _clamp(int(round(x2)), x1 + 1, W), _clamp(int(round(y2)), y1 + 1, H)
        med = ring_median(img, (x1, y1, x2, y2))
        mask = Image.new("L", (W, H), 0)
        mpx = mask.load()
        for y in range(y1, y2):
            for x in range(x1, x2):
                mpx[x, y] = 255
        mask = mask.filter(ImageFilter.GaussianBlur(3))
        img = Image.composite(Image.new("L", (W, H), med), img, mask)
    return img


def expanded_boxes(boxes: list, margin: int = 5) -> list:
    return [[max(0, b[0] - margin), max(0, b[1] - margin), min(512, b[2] + margin), min(512, b[3] + margin)]
            for b in boxes]


def random_boxes(boxes: list, key: str, size: int = 512) -> list:
    """与每个 GT 框同尺寸、IoU=0 的随机对照框。"""
    rng = random.Random(int(hashlib.md5(key.encode("utf-8")).hexdigest()[:12], 16))
    exp = expanded_boxes(boxes, margin=10)
    out = []
    for b in boxes:
        w, h = int(b[2] - b[0]), int(b[3] - b[1])
        placed = None
        for _ in range(500):
            x = rng.randint(0, size - w)
            y = rng.randint(0, size - h)
            r = (x, y, x + w, y + h)
            ok = True
            for e in exp:
                ix = max(0, min(r[2], e[2]) - max(r[0], e[0]))
                iy = max(0, min(r[3], e[3]) - max(r[1], e[1]))
                if ix > 0 and iy > 0:
                    ok = False
                    break
            if ok:
                placed = list(r)
                break
        if placed:  # 500 次未放下则跳过该框（极端大框）
            out.append(placed)
    return out


# ---------------------------------------------------------------- S4 网格

def grid_cell(boxes: list, n: int = 3, size: int = 512) -> str:
    """最大 GT 框中心所在格子，标签如 B2。"""
    b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    row = min(int(cy / (size / n)), n - 1)
    col = min(int(cx / (size / n)), n - 1)
    return f"{chr(65 + row)}{col + 1}"


S4_GRID_OPTIONS = [f"{chr(65 + r)}{c + 1}" for r in range(3) for c in range(3)]


def s4_question() -> str:
    return ("Divide this radiograph into a 3×3 grid: rows A (top), B (middle), C (bottom); "
            "columns 1 (left), 2 (middle), 3 (right).\n"
            "The primary (largest) fracture lies in which cell? Answer with the cell label only "
            "(e.g., B2).\nOptions:\n" + "\n".join(f"{o}." for o in S4_GRID_OPTIONS))


# ---------------------------------------------------------------- 主流程

def load_source(data_root: Path) -> dict:
    by_task = {t: [] for t in TASKS}
    for line in (data_root / "annotations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_task[r["Task"]].append(r)
    return by_task


def sample_s0(by_task: dict, n_per_task: int) -> list:
    sample = []
    for t in TASKS:
        rows = by_task[t]
        random.Random(SAMPLING_SEED).shuffle(rows)
        if t == "T5":
            cnt_quota = max(1, round(n_per_task * 0.3))
            cnt = [r for r in rows if r["AnswerType"] == "integer"]
            lvl = [r for r in rows if r["AnswerType"] != "integer"]
            sample += cnt[:cnt_quota] + lvl[:n_per_task - cnt_quota]
        else:
            sample += rows[:n_per_task]
    return sample


def tag_record(rec: dict, subset: str, image_root: str, **extra) -> dict:
    out = dict(rec)
    out["pair_id"] = rec["ID"]
    out["subset"] = subset
    out["image_root"] = image_root
    out["ID"] = f"{rec['ID']}__{subset}"
    out.update(extra)
    return out


def write_subset(out_root: Path, name: str, records: list):
    d = out_root / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / "annotations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--n-per-task", type=int, default=200)
    ap.add_argument("--out", type=Path, default=paths.SUBSETS)
    ap.add_argument("--subsets", default="S0-main,S1-occlude-lesion,S1-occlude-random,S2-textonly,S3-P1-paraphrase,S3-P2-mcq,S3-P3-context,S4-grid")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    wanted = {s.strip() for s in args.subsets.split(",")}
    if args.out.exists() and args.force:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    by_task = load_source(args.data_root)
    s0 = sample_s0(by_task, args.n_per_task)
    counts = {"S0-main": {t: sum(1 for r in s0 if r["Task"] == t) for t in TASKS}}
    print("S0 抽样:", counts["S0-main"])

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_root": str(args.data_root.resolve()),
        "n_per_task": args.n_per_task,
        "sampling_seed": SAMPLING_SEED,
        "build_seed": SEED,
        "schema_additions": {
            "pair_id": "原数据集 ID，跨子集配对键",
            "subset": "子集标签",
            "image_root": "source=相对 data_root / subset=相对本子集目录 / none=无图",
            "Options/AnswerLetter": "S3-P2 MCQ 字段（letter→value→display）",
            "grid_answer": "S4 的 GT 格子标签",
        },
        "subsets": {},
    }

    def emit(name: str, records: list, note: str):
        if name not in wanted:
            return
        write_subset(args.out, name, records)
        manifest["subsets"][name] = {
            "n": len(records),
            "by_task": dict(sorted(Counter(r["Task"] for r in records).items())),
            "note": note,
        }
        print(f"{name}: {len(records)} 条 -> {args.out / name}")

    # S0
    emit("S0-main", [tag_record(r, "S0", "source") for r in s0], "主验证集 n=%d/任务" % args.n_per_task)

    # S1（仅 T2）
    t2 = [r for r in s0 if r["Task"] == "T2"]
    lesion_recs, random_recs = [], []
    for r in t2:
        src_img = (args.data_root / r["Image"]).resolve()
        img = Image.open(src_img).convert("L")
        gt_boxes = r["Grounding"]["boxes"]
        exp = expanded_boxes(gt_boxes)
        # 病灶遮挡
        im1 = occlude(img.copy(), exp)
        p1 = args.out / "S1-occlude-lesion" / "images" / "T2" / f"{r['ID']}__S1-occlude-lesion.jpg"
        p1.parent.mkdir(parents=True, exist_ok=True)
        im1.save(p1, quality=95)
        lesion_recs.append(tag_record(r, "S1-occlude-lesion", "subset", Image="images/T2/" + p1.name))
        # 随机对照遮挡
        rb = random_boxes(gt_boxes, r["ID"])
        if rb:
            im2 = occlude(img.copy(), rb)
            p2 = args.out / "S1-occlude-random" / "images" / "T2" / f"{r['ID']}__S1-occlude-random.jpg"
            p2.parent.mkdir(parents=True, exist_ok=True)
            im2.save(p2, quality=95)
            random_recs.append(tag_record(r, "S1-occlude-random", "subset", Image="images/T2/" + p2.name,
                                           random_boxes=rb))
    emit("S1-occlude-lesion", lesion_recs, "T2 病灶遮挡：GT框+5px，20px环带中值填充，σ=3羽化")
    emit("S1-occlude-random", random_recs, "T2 随机对照：同尺寸、IoU=0（random_boxes 字段记录位置）")

    # S2 纯文本
    emit("S2-textonly", [tag_record(r, "S2-textonly", "none", Image=None) for r in s0],
         "纯文本地板：去图，题干原样（T3 码表与 T6 性别按计划保留）")

    # S3-P1 改写
    p1_recs = []
    for r in s0:
        rec = tag_record(r, "S3-P1-paraphrase", "source")
        rec["orig_question"] = r["Question"]
        rec["Question"] = paraphrase(rec)
        p1_recs.append(rec)
    emit("S3-P1-paraphrase", p1_recs, "题干改写（首句模板替换，定义块保留；orig_question 留档）")

    # S3-P2 MCQ
    mcq_recs = []
    for r in s0:
        if not MCQ_ELIGIBLE.get(r["Task"]):
            continue
        made = make_mcq(r)
        if not made:
            continue
        q, options, ans_letter = made
        rec = tag_record(r, "S3-P2-mcq", "source", Options=options, AnswerLetter=ans_letter)
        rec["orig_question"] = r["Question"]
        rec["Question"] = q
        mcq_recs.append(rec)
    emit("S3-P2-mcq", mcq_recs, "MCQ化：T1/T4/T5/T6，干扰项=GT邻域；AnswerLetter 为 GT 字母")

    # S3-P3 上下文注入
    p3_recs = []
    for r in s0:
        ctx = P3_CONTEXT[stable_pick(r["ID"], len(P3_CONTEXT))]
        rec = tag_record(r, "S3-P3-context", "source")
        rec["orig_question"] = r["Question"]
        rec["Question"] = ctx + "\n" + r["Question"]
        rec["injected_context"] = ctx
        p3_recs.append(rec)
    emit("S3-P3-context", p3_recs, "题干前注入1句无关临床背景")

    # S4 网格
    s4_recs = []
    for r in t2:
        cell = grid_cell(r["Grounding"]["boxes"])
        rec = tag_record(r, "S4-grid", "source", grid_answer=cell)
        rec["orig_question"] = r["Question"]
        rec["Question"] = s4_question()
        s4_recs.append(rec)
    emit("S4-grid", s4_recs, "3×3网格锚定：GT=最大GT框中心所在格，9选1")

    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("manifest ->", args.out / "manifest.json")


if __name__ == "__main__":
    main()
