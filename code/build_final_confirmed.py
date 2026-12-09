# -*- coding: utf-8 -*-
"""OrthoBench-VG 最终确认版构建脚本。

以 OrthoBench-VG-unified-v2 的 9,500 条标注为输入，按同质化审查结论剔除冗余
记录，输出最终确认版 OrthoBench-VG-final：

- T1 MURA：同一检查(study)多张投照位共享同一标签，仅保留编号最小的 1 张；
  同一患者的多个检查仅保留 1 个（优先保留全局更稀有的标签）。
- T2 / T3 / T6：图像零重复、患者零交叉，全部保留。
- T4 OAI-KL：同一患者的双膝样本仅保留 1 膝（优先保留全局更稀有的 KL 级别）。
- T4 VerSe-Genant：159 张唯一图像被问 1-10 个椎体问题；每图保留 <=3 条，
  阳性(分级>0)优先（每图至多 2 条），其余以 1 条阴性补足；无阳性图仅留 1 条阴性。
- T5 VerSe：1000 条问答仅 158 张唯一图像（842 条完全重复图）；每图保留 <=3 条：
  1 条 visible 计数 + 1 条边界定位(highest/lowest 全局交替) + 1 条 ordinal
  （取该图可用序号的中位数）；缺少某类时以次优先类别补足，不超过 3 条。

所有规则确定性执行（无随机抽样），被剔除记录连同原因写入 removed_records.jsonl。
"""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
SRC = BUILD / "OrthoBench-VG-unified-v2" / "annotations.jsonl"
IMG_ROOT = BUILD / "OrthoBench-VG-unified"
OUT = BUILD / "OrthoBench-VG-final"

REASONS = {
    "T1": "T1_study_view_redundant",
    "T1P": "T1_same_patient_multi_study",
    "T4O": "T4_oai_same_patient_both_knees",
    "T4G": "T4_genant_vertebra_question_redundant",
    "T5": "T5_image_question_redundant",
}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def t1_keep(records):
    """每个 study 只保留编号最小的一张图。"""
    by_study = defaultdict(list)
    for r in records:
        by_study["/".join(r["SourceID"].split("/")[:-1])].append(r)
    keep, drop = [], []
    for _, rs in sorted(by_study.items()):
        rs = sorted(rs, key=lambda r: r["SourceID"])
        keep.append(rs[0])
        drop.extend(rs[1:])
    return keep, drop


def t1_patient_keep(records):
    """每位患者仅保留 1 个检查：优先保留全局更稀有的标签以维持均衡。"""
    label_freq = Counter(r["Answer"] for r in records)
    by_patient = defaultdict(list)
    for r in records:
        by_patient[r["SourceID"].split("/")[2]].append(r)
    keep, drop = [], []
    for _, rs in sorted(by_patient.items()):
        rs = sorted(rs, key=lambda r: (-label_freq[r["Answer"]], r["SourceID"]))
        keep.append(rs[0])
        drop.extend(rs[1:])
    return keep, drop


def t4_oai_keep(records):
    """每位患者仅保留 1 个膝关节：优先保留全局更稀有的 KL 级别。"""
    grade_freq = Counter(r["Answer"] for r in records)
    by_patient = defaultdict(list)
    for r in records:
        by_patient[r["SourceID"].split("_")[0]].append(r)
    keep, drop = [], []
    for _, rs in sorted(by_patient.items()):
        rs = sorted(rs, key=lambda r: (-grade_freq[r["Answer"]], r["SourceID"]))
        keep.append(rs[0])
        drop.extend(rs[1:])
    return keep, drop


def t5_keep(records):
    """每张唯一图像保留 <=3 条：count + 1 边界 + 1 中位 ordinal。"""
    by_img = defaultdict(list)
    for r in records:
        h = md5(IMG_ROOT / r["Image"].replace("../OrthoBench-VG-unified/", ""))
        by_img[h].append(r)
    # 断言：同一图像组不跨受试者
    for h, rs in by_img.items():
        subjects = {r["SourceID"].split("_")[0] for r in rs}
        assert len(subjects) == 1, f"image group {h[:8]} spans subjects {subjects}"

    keep, drop = [], []
    for i, (h, rs) in enumerate(sorted(by_img.items(), key=lambda kv: kv[1][0]["ID"])):
        visible = [r for r in rs if r["Metadata"]["variant"] == "visible"]
        anchored = [r for r in rs if r["Metadata"]["variant"] == "anchored"]
        boundary = [r for r in anchored if re.search(r"_(highest|lowest)_", r["SourceID"])]
        ordinal = []
        for r in anchored:
            m = re.search(r"_ordinal_(\d+)$", r["SourceID"])
            if m:
                ordinal.append((int(m.group(1)), r))
        ordinal.sort(key=lambda x: (x[0], x[1]["ID"]))

        chosen = list(visible)  # 1 条计数
        # 1 条边界：全局交替 highest/lowest，组内优先取目标方向，缺失则取另一方向
        want_high = i % 2 == 0
        pool = [r for r in boundary if ("highest" in r["SourceID"]) == want_high] or boundary
        if pool:
            chosen.append(sorted(pool, key=lambda r: r["ID"])[0])
        # 1 条 ordinal：中位序号；无 ordinal 时用未选边界补足
        if ordinal:
            chosen.append(ordinal[len(ordinal) // 2][1])
        else:
            rest = [r for r in boundary if r not in chosen]
            if rest:
                chosen.append(sorted(rest, key=lambda r: r["ID"])[0])

        keep.extend(chosen[:3])
        drop.extend([r for r in rs if r not in chosen[:3]])
    return keep, drop


def t4_genant_keep(records):
    """每图保留 <=3 条：阳性优先（至多 2），再补 1 条阴性；无阳性图只留 1 条阴性。"""
    by_img = defaultdict(list)
    for r in records:
        by_img[r["SourceID"].split("_")[0]].append(r)
    keep, drop = [], []
    for _, rs in sorted(by_img.items()):
        positives = sorted(
            (r for r in rs if int(r["Answer"]) > 0), key=lambda r: (-int(r["Answer"]), r["ID"])
        )
        negatives = sorted(
            (r for r in rs if int(r["Answer"]) == 0), key=lambda r: r["ID"]
        )
        chosen = positives[:2]
        if negatives:
            chosen.append(negatives[0])
        chosen = chosen[:3]
        keep.extend(chosen)
        drop.extend([r for r in rs if r not in chosen])
    return keep, drop


def main():
    global SRC, IMG_ROOT, OUT
    ap = argparse.ArgumentParser(description="Step 3 of the data build: homogeneity audit, v2 -> OrthoBench-VG-final.")
    ap.add_argument("--v2", type=Path, default=SRC.parent, help="folder with the v2 annotations.jsonl")
    ap.add_argument("--v1", type=Path, default=IMG_ROOT, help="v1 folder holding images/")
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    SRC, IMG_ROOT, OUT = args.v2 / "annotations.jsonl", args.v1, args.output
    records = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 9500

    keep, removed = [], []

    t1 = [r for r in records if r["Task"] == "T1"]
    k, d = t1_keep(t1)
    k, d2 = t1_patient_keep(k)
    keep += k
    removed += [(r, REASONS["T1"]) for r in d]
    removed += [(r, REASONS["T1P"]) for r in d2]

    t2 = [r for r in records if r["Task"] == "T2"]
    t3 = [r for r in records if r["Task"] == "T3"]
    t6 = [r for r in records if r["Task"] == "T6"]
    t4_oai = [r for r in records if r["Dataset"] == "OAI-KL"]
    k, d = t4_oai_keep(t4_oai)
    keep += t2 + t3 + t6 + k
    removed += [(r, REASONS["T4O"]) for r in d]

    t4g = [r for r in records if r["Dataset"] == "VerSe-Genant"]
    k, d = t4_genant_keep(t4g)
    keep += k
    removed += [(r, REASONS["T4G"]) for r in d]

    t5 = [r for r in records if r["Task"] == "T5"]
    k, d = t5_keep(t5)
    keep += k
    removed += [(r, REASONS["T5"]) for r in d]

    assert len(keep) + len(removed) == 9500
    keep.sort(key=lambda r: r["ID"])
    removed.sort(key=lambda r: r[0]["ID"])

    # 输出目录：仅清理生成物，保留手工文档（README/final_report）
    if (OUT / "images").exists():
        shutil.rmtree(OUT / "images")
    OUT.mkdir(exist_ok=True)
    (OUT / "images").mkdir(parents=True)

    # 字节级相同的图像合并为单文件：同任务内 MD5 相同的记录统一引用组首文件，
    # 使图像文件数与逻辑唯一图像数一致，避免复制冗余文件。
    by_md5 = defaultdict(list)
    for r in keep:
        rel = r["Image"].replace("../OrthoBench-VG-unified/", "")
        by_md5[(r["Task"], md5(IMG_ROOT / rel))].append(r)
    canonical = {}  # id(record) -> 组首相对路径
    for _, rs in by_md5.items():
        first = min(rs, key=lambda r: r["ID"])
        base = first["Image"].replace("../OrthoBench-VG-unified/", "")
        for r in rs:
            canonical[id(r)] = base

    # 复制保留图像并改写为 final 目录内的相对路径
    copied = set()
    for r in keep:
        rel = canonical[id(r)]
        if rel not in copied:
            dst = OUT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(IMG_ROOT / rel, dst)
            copied.add(rel)
        r["Image"] = rel

    # 写 annotations.jsonl
    with (OUT / "annotations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 写 removed_records.jsonl
    with (OUT / "removed_records.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r, reason in removed:
            f.write(json.dumps({"ID": r["ID"], "Task": r["Task"], "Dataset": r["Dataset"],
                                "SourceID": r["SourceID"], "reason": reason},
                               ensure_ascii=False) + "\n")

    # 写 questions_answers.txt（人工检查用）
    with (OUT / "questions_answers.txt").open("w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write("\t".join([
                r["ID"], r["Task"], r["Dataset"], r["Image"],
                r["Question"].replace("\n", " ").replace("\t", " "),
                json.dumps(r["Answer"], ensure_ascii=False),
            ]) + "\n")

    # 汇总
    per_task_before = Counter(r["Task"] for r in records)
    per_task_after = Counter(r["Task"] for r in keep)
    per_reason = Counter(reason for _, reason in removed)
    summary = {
        "source": "OrthoBench-VG-unified-v2 (9500 records)",
        "total_before": len(records),
        "total_after": len(keep),
        "removed": len(removed),
        "per_task_before": dict(sorted(per_task_before.items())),
        "per_task_after": dict(sorted(per_task_after.items())),
        "removed_by_reason": dict(sorted(per_reason.items())),
        "unique_images_after": len(copied),
    }
    (OUT / "dedup_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
