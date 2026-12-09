#!/usr/bin/env python3
"""Build the 9,500-sample OrthoBench-VG unified main set."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps


SEED = 20260817
IMAGE_SIZE = 512
# Root folder holding the five source datasets (see README, "Rebuilding the images").
# Set with --source-root or the ORTHOBENCH_SOURCE_ROOT environment variable.
DATA_ROOT: Path | None = None
RSNA_DIR = "RSNA-BoneAge"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "build" / "OrthoBench-VG-unified"

TASK_NAMES = {
    "T1": "Abnormality detection",
    "T2": "Fracture localization",
    "T3": "Fracture classification",
    "T4": "Degeneration grading",
    "T5": "Vertebral counting and structure",
    "T6": "Bone age estimation",
}

VERTEBRA_NAMES = {
    **{i: f"C{i}" for i in range(1, 8)},
    **{i + 7: f"T{i}" for i in range(1, 13)},
    **{i + 19: f"L{i}" for i in range(1, 7)},
    28: "T13",
}
VERTEBRA_LABELS = {v: k for k, v in VERTEBRA_NAMES.items()}


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def balanced_take(
    records: Iterable[dict[str, Any]], n: int, keys: tuple[str, ...], rng: random.Random
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[tuple(record.get(key) for key in keys)].append(record)
    for values in groups.values():
        rng.shuffle(values)
    ordered_keys = sorted(groups, key=lambda item: tuple(str(v) for v in item))
    chosen: list[dict[str, Any]] = []
    while len(chosen) < n:
        progressed = False
        for key in ordered_keys:
            if groups[key]:
                chosen.append(groups[key].pop())
                progressed = True
                if len(chosen) == n:
                    break
        if not progressed:
            break
    if len(chosen) != n:
        raise RuntimeError(f"Requested {n} samples but only {len(chosen)} are available")
    return chosen


def image_to_canvas(image: Image.Image, crop: tuple[int, int, int, int] | None = None) -> tuple[Image.Image, dict[str, float]]:
    image = ImageOps.exif_transpose(image)
    if crop:
        image = image.crop(crop)
    if image.mode in {"I", "I;16", "I;16B", "I;16L", "F"}:
        pixels = np.asarray(image, dtype=np.float32)
        valid = pixels[np.isfinite(pixels) & (pixels > 0)]
        if valid.size:
            low, high = np.percentile(valid, [0.5, 99.5])
            if high <= low:
                low, high = float(valid.min()), float(valid.max())
            pixels = np.clip((pixels - low) * 255.0 / max(high - low, 1.0), 0, 255)
        else:
            pixels = np.zeros_like(pixels)
        image = Image.fromarray(pixels.astype(np.uint8), mode="L")
    else:
        image = image.convert("L")
    width, height = image.size
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    offset_x = (IMAGE_SIZE - new_width) // 2
    offset_y = (IMAGE_SIZE - new_height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas, {
        "source_width": width,
        "source_height": height,
        "scale": scale,
        "offset_x": offset_x,
        "offset_y": offset_y,
    }


def save_image(
    source: Path | bytes,
    destination: Path,
    crop: tuple[int, int, int, int] | None = None,
) -> dict[str, float]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(source, bytes):
        handle = io.BytesIO(source)
        image = Image.open(handle)
    else:
        image = Image.open(source)
    with image:
        canvas, transform = image_to_canvas(image, crop)
        canvas.save(destination, format="JPEG", quality=92, optimize=True)
    return transform


def transform_boxes(boxes: list[list[int]], transform: dict[str, float]) -> list[list[int]]:
    scale = transform["scale"]
    ox = transform["offset_x"]
    oy = transform["offset_y"]
    result = []
    for x1, y1, x2, y2 in boxes:
        result.append([
            max(0, min(IMAGE_SIZE - 1, round(x1 * scale + ox))),
            max(0, min(IMAGE_SIZE - 1, round(y1 * scale + oy))),
            max(0, min(IMAGE_SIZE, round(x2 * scale + ox))),
            max(0, min(IMAGE_SIZE, round(y2 * scale + oy))),
        ])
    return result


def relativize(value: Any) -> Any:
    """Store source paths relative to DATA_ROOT (POSIX style) so outputs carry no local paths."""
    if isinstance(value, dict):
        return {k: relativize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relativize(v) for v in value]
    if isinstance(value, str) and DATA_ROOT is not None:
        path = Path(value)
        if path.is_absolute() and path.is_relative_to(DATA_ROOT):
            return path.relative_to(DATA_ROOT).as_posix()
    return value


class Builder:
    def __init__(self, output: Path, force: bool = False) -> None:
        self.output = output
        if output.exists():
            if not force:
                raise FileExistsError(f"Output already exists: {output}. Use --force to rebuild.")
            shutil.rmtree(output)
        (output / "images").mkdir(parents=True)
        self.records: list[dict[str, Any]] = []
        self.rng = random.Random(SEED)
        self.counters: Counter[str] = Counter()
        self.notes: list[str] = []

    def add(
        self,
        task: str,
        dataset: str,
        source_id: str,
        question: str,
        answer: Any,
        answer_type: str,
        image_source: Path | bytes,
        metadata: dict[str, Any],
        source: dict[str, Any],
        grounding: dict[str, Any] | None = None,
        crop: tuple[int, int, int, int] | None = None,
        source_boxes: list[list[int]] | None = None,
    ) -> None:
        self.counters[task] += 1
        sample_id = f"OBVG-{task}-{self.counters[task]:05d}"
        relative_image = Path("images") / task / f"{sample_id}.jpg"
        transform = save_image(image_source, self.output / relative_image, crop=crop)
        if source_boxes is not None:
            boxes = transform_boxes(source_boxes, transform)
            grounding = {
                "available": True,
                "type": "bbox_2d",
                "coordinate_system": "xyxy_pixels_on_512_canvas",
                "boxes": boxes,
            }
            if task == "T2":
                answer = {"boxes": boxes}
        elif grounding is None:
            grounding = {"available": False, "type": None}

        self.records.append(
            {
                "ID": sample_id,
                "Task": task,
                "TaskName": TASK_NAMES[task],
                "Dataset": dataset,
                "SourceID": source_id,
                "Image": relative_image.as_posix(),
                "Question": question,
                "Options": None,
                "Answer": answer,
                "AnswerType": answer_type,
                "Grounding": relativize(grounding),
                "Metadata": metadata,
                "Source": relativize(source),
            }
        )

    def build_t1(self) -> None:
        root = DATA_ROOT / "MURA"
        rows = read_csv(root / "mura_v1_1.csv")
        candidates = []
        for row in rows:
            rel = Path(row["file_name"])
            path = root / "MURA-v1.1_files" / rel
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
                continue
            parts = rel.parts
            body_part = next((p.removeprefix("XR_") for p in parts if p.startswith("XR_")), "UNKNOWN")
            label = "abnormal" if "_positive" in rel.as_posix() else "normal"
            candidates.append({"path": path, "rel": rel, "body_part": body_part, "label": label, "split": parts[0]})
        selected = balanced_take(candidates, 2000, ("body_part", "label"), self.rng)
        for item in selected:
            self.add(
                "T1", "MURA", item["rel"].as_posix(),
                "Does this musculoskeletal radiograph show an abnormality? Answer normal or abnormal.",
                item["label"], "classification", item["path"],
                {"body_part": item["body_part"], "split": item["split"]},
                {"path": str(item["path"]), "label_rule": "MURA study directory suffix"},
            )
        self.notes.append("T1 uses MURA only because the supplied FracAtlas directory contains annotations but no source images.")

    def load_graz(self) -> tuple[list[dict[str, Any]], dict[str, zipfile.ZipFile], zipfile.ZipFile]:
        root = DATA_ROOT / "GRAZPEDWRI"
        rows = {row["filestem"]: row for row in read_csv(root / "dataset.csv")}
        annotation_zip = zipfile.ZipFile(root / "folder_structure.zip")
        boxes_by_stem: dict[str, list[list[int]]] = defaultdict(list)
        for name in annotation_zip.namelist():
            if not name.startswith("pascalvoc/") or not name.endswith(".xml"):
                continue
            xml_root = ET.fromstring(annotation_zip.read(name))
            stem = Path(name).stem
            for obj in xml_root.findall("object"):
                if clean(obj.findtext("name")) != "fracture":
                    continue
                box = obj.find("bndbox")
                if box is None:
                    continue
                boxes_by_stem[stem].append([
                    int(clean(box.findtext("xmin"))), int(clean(box.findtext("ymin"))),
                    int(clean(box.findtext("xmax"))), int(clean(box.findtext("ymax"))),
                ])
        image_zips: dict[str, zipfile.ZipFile] = {}
        for path in sorted(root.glob("images_part*.zip")):
            archive = zipfile.ZipFile(path)
            for name in archive.namelist():
                if name.lower().endswith(".png"):
                    image_zips[Path(name).stem] = archive
        candidates = []
        for stem, boxes in boxes_by_stem.items():
            if stem not in rows or stem not in image_zips:
                continue
            candidates.append({"stem": stem, "boxes": boxes, "row": rows[stem]})
        return candidates, image_zips, annotation_zip

    def build_t2_t3(self) -> None:
        candidates, archives, annotation_zip = self.load_graz()
        try:
            t2 = balanced_take(
                [{**item, "laterality": clean(item["row"].get("laterality")), "projection": clean(item["row"].get("projection"))} for item in candidates],
                2000, ("laterality", "projection"), self.rng,
            )
            t2_stems = {item["stem"] for item in t2}
            t3_candidates = []
            for item in candidates:
                ao = clean(item["row"].get("ao_classification"))
                if ao and item["stem"] not in t2_stems:
                    t3_candidates.append({**item, "ao": ao})
            t3 = balanced_take(t3_candidates, 1500, ("ao",), self.rng)

            for item in t2:
                archive = archives[item["stem"]]
                image_bytes = archive.read(f"{item['stem']}.png")
                row = item["row"]
                self.add(
                    "T2", "GRAZPEDWRI-DX", item["stem"],
                    "Localize every visible fracture. Return all fracture bounding boxes as [x1, y1, x2, y2].",
                    None, "bbox_list", image_bytes,
                    {"body_part": "wrist", "age_years": clean(row.get("age")), "gender": clean(row.get("gender")),
                     "laterality": clean(row.get("laterality")), "projection": clean(row.get("projection"))},
                    {"archive": str(Path(archive.filename)), "entry": f"{item['stem']}.png",
                     "annotation_archive": str(Path(annotation_zip.filename)), "annotation_entry": f"pascalvoc/{item['stem']}.xml"},
                    source_boxes=item["boxes"],
                )

            for item in t3:
                archive = archives[item["stem"]]
                image_bytes = archive.read(f"{item['stem']}.png")
                row = item["row"]
                self.add(
                    "T3", "GRAZPEDWRI-DX", item["stem"],
                    "What is the AO/OTA fracture classification shown in this pediatric wrist radiograph?",
                    item["ao"], "classification", image_bytes,
                    {"body_part": "pediatric wrist", "age_years": clean(row.get("age")), "gender": clean(row.get("gender")),
                     "laterality": clean(row.get("laterality")), "projection": clean(row.get("projection"))},
                    {"archive": str(Path(archive.filename)), "entry": f"{item['stem']}.png",
                     "annotation_archive": str(Path(annotation_zip.filename)), "annotation_entry": f"pascalvoc/{item['stem']}.xml",
                     "label_column": "ao_classification"},
                    source_boxes=item["boxes"],
                )
        finally:
            unique_archives = {id(archive): archive for archive in archives.values()}
            for archive in unique_archives.values():
                archive.close()
            annotation_zip.close()
        self.notes.append("T2 uses GRAZPEDWRI-DX only because the supplied FracAtlas directory contains no source images.")

    def verse_preview_index(self) -> dict[str, tuple[Path, Path | None, Path | None]]:
        root = DATA_ROOT / "VerSe"
        result: dict[str, tuple[Path, Path | None, Path | None]] = {}
        for preview in sorted(root.rglob("*_seg-vert_snp.png")):
            subject = preview.name.split("_seg-vert_snp.png")[0]
            ctd = preview.with_name(preview.name.replace("_seg-vert_snp.png", "_seg-vb_ctd.json"))
            mask = preview.with_name(preview.name.replace("_seg-vert_snp.png", "_seg-vert_msk.nii.gz"))
            result.setdefault(subject, (preview, ctd if ctd.is_file() else None, mask if mask.is_file() else None))
        return result

    @staticmethod
    def middle_sagittal_crop(path: Path) -> tuple[int, int, int, int]:
        with Image.open(path) as image:
            width, height = image.size
        return (width // 3, 0, (2 * width) // 3, height)

    def build_t4(self) -> None:
        oai_root = DATA_ROOT / "OAI-KL" / "KneeXrayData" / "ClsKLData" / "kneeKL224"
        oai = []
        for path in oai_root.rglob("*.png"):
            grade = path.parent.name
            if grade not in {"0", "1", "2", "3", "4"}:
                continue
            split = path.parent.parent.name
            oai.append({"path": path, "grade": int(grade), "split": split})
        for item in balanced_take(oai, 1500, ("grade", "split"), self.rng):
            self.add(
                "T4", "OAI-KL", item["path"].stem,
                "What is the Kellgren-Lawrence osteoarthritis grade (0-4) for this knee radiograph?",
                item["grade"], "ordinal", item["path"],
                {"body_part": "knee", "grading_system": "Kellgren-Lawrence", "split": item["split"]},
                {"path": str(item["path"]), "label_rule": "parent directory 0-4"},
            )

        previews = self.verse_preview_index()
        fracture_csv = DATA_ROOT / "VerSe" / "dataset-verse20fracture_data" / "Genant_Fractures_thoracolumbar_reference.csv"
        verse_candidates = []
        for row in read_csv(fracture_csv, delimiter=";"):
            subject = f"sub-verse{int(row['ID']):03d}"
            if subject not in previews:
                continue
            preview, ctd_path, mask_path = previews[subject]
            points = []
            if ctd_path:
                payload = json.loads(ctd_path.read_text(encoding="utf-8"))
                points = [entry for entry in payload if "label" in entry]
            point_by_label = {int(point["label"]): point for point in points}
            for vertebra, value in row.items():
                value = clean(value)
                if vertebra == "ID" or value not in {"0", "1", "2", "3"}:
                    continue
                numeric_label = VERTEBRA_LABELS.get(vertebra)
                verse_candidates.append({
                    "subject": subject, "preview": preview, "ctd": ctd_path, "mask": mask_path,
                    "vertebra": vertebra, "numeric_label": numeric_label, "grade": int(value),
                    "point": point_by_label.get(numeric_label),
                })
        selected = balanced_take(verse_candidates, 500, ("grade", "vertebra"), self.rng)
        for item in selected:
            grounding = {
                "available": bool(item["point"] or item["mask"]),
                "type": "centroid_3d_and_segmentation_mask",
                "vertebra": item["vertebra"],
                "centroid": item["point"],
                "mask_path": str(item["mask"]) if item["mask"] else None,
            }
            self.add(
                "T4", "VerSe-Genant", f"{item['subject']}_{item['vertebra']}",
                f"What is the Genant compression-fracture grade (0-3) of vertebra {item['vertebra']}?",
                item["grade"], "ordinal", item["preview"],
                {"body_part": "spine", "vertebra": item["vertebra"], "grading_system": "Genant"},
                {"path": str(item["preview"]), "label_file": str(fracture_csv), "centroid_file": str(item["ctd"]) if item["ctd"] else None},
                grounding=grounding, crop=self.middle_sagittal_crop(item["preview"]),
            )

    def build_t5(self) -> None:
        candidates = []
        for subject, (preview, ctd_path, mask_path) in self.verse_preview_index().items():
            if not ctd_path:
                continue
            payload = json.loads(ctd_path.read_text(encoding="utf-8"))
            points = [entry for entry in payload if "label" in entry and int(entry["label"]) in VERTEBRA_NAMES]
            if not points:
                continue
            labels = sorted(int(point["label"]) for point in points)
            common = {"subject": subject, "preview": preview, "ctd": ctd_path, "mask": mask_path, "points": points}
            candidates.extend([
                {**common, "kind": "count", "answer": len(labels)},
                {**common, "kind": "highest", "answer": VERTEBRA_NAMES[labels[0]]},
                {**common, "kind": "lowest", "answer": VERTEBRA_NAMES[labels[-1]]},
            ])
            for ordinal, label in enumerate(labels, 1):
                candidates.append({
                    **common,
                    "kind": "ordinal",
                    "ordinal": ordinal,
                    "answer": VERTEBRA_NAMES[label],
                })
        selected = balanced_take(candidates, 1000, ("kind",), self.rng)
        questions = {
            "count": "How many vertebrae are segmented in this sagittal CT view?",
            "highest": "What is the most cranial segmented vertebral level in this sagittal CT view?",
            "lowest": "What is the most caudal segmented vertebral level in this sagittal CT view?",
        }
        for item in selected:
            grounding = {
                "available": True,
                "type": "centroids_3d_and_segmentation_mask",
                "centroids": item["points"],
                "mask_path": str(item["mask"]) if item["mask"] else None,
            }
            self.add(
                "T5", "VerSe", f"{item['subject']}_{item['kind']}_{item.get('ordinal', '')}",
                (f"Counting segmented vertebrae from cranial to caudal, what vertebral level is number {item['ordinal']}?"
                 if item["kind"] == "ordinal" else questions[item["kind"]]),
                item["answer"], "integer" if item["kind"] == "count" else "classification",
                item["preview"], {"body_part": "spine", "probe": item["kind"]},
                {"path": str(item["preview"]), "centroid_file": str(item["ctd"])},
                grounding=grounding, crop=self.middle_sagittal_crop(item["preview"]),
            )

    def build_t6(self) -> None:
        root = DATA_ROOT / RSNA_DIR
        label_path = root / "Bone Age Validation Set" / "Validation Dataset.csv"
        image_index = {path.stem: path for path in (root / "Bone Age Validation Set").rglob("*.png")}
        candidates = []
        for row in read_csv(label_path):
            image_id = clean(row["Image ID"])
            path = image_index.get(image_id)
            if not path:
                continue
            age = int(row["Bone Age (months)"])
            male = clean(row["male"]).upper() == "TRUE"
            candidates.append({"path": path, "image_id": image_id, "age": age, "sex": "male" if male else "female", "age_bin": age // 24})
        selected = balanced_take(candidates, 1000, ("sex", "age_bin"), self.rng)
        for item in selected:
            self.add(
                "T6", "RSNA Pediatric Bone Age", item["image_id"],
                f"The patient is {item['sex']}. Estimate the skeletal bone age in months from this hand radiograph.",
                item["age"], "regression_months", item["path"],
                {"body_part": "hand/wrist", "sex": item["sex"]},
                {"path": str(item["path"]), "label_file": str(label_path), "label_column": "Bone Age (months)"},
            )
        self.notes.append("T6 uses the labeled RSNA validation images because the supplied 12,611-image training directory has no training label CSV.")

    def write_outputs(self) -> None:
        expected = {"T1": 2000, "T2": 2000, "T3": 1500, "T4": 2000, "T5": 1000, "T6": 1000}
        actual = Counter(record["Task"] for record in self.records)
        if dict(actual) != expected:
            raise RuntimeError(f"Task counts do not match plan: {dict(actual)}")
        annotations = self.output / "annotations.jsonl"
        with annotations.open("w", encoding="utf-8", newline="\n") as handle:
            for record in self.records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        with (self.output / "questions_answers.txt").open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("ID\tImage\tQuestion\tAnswer\n")
            for record in self.records:
                answer = json.dumps(record["Answer"], ensure_ascii=False, separators=(",", ":"))
                handle.write(f"{record['ID']}\t{record['Image']}\t{record['Question']}\t{answer}\n")
        audit = {
            "seed": SEED,
            "image_policy": {
                "size": [IMAGE_SIZE, IMAGE_SIZE], "mode": "grayscale", "format": "JPEG",
                "resize": "aspect-preserving letterbox",
                "high_bit_depth_normalization": "non-zero 0.5th-99.5th percentile window",
            },
            "total_records": len(self.records),
            "task_counts": dict(actual),
            "dataset_counts": dict(Counter(record["Dataset"] for record in self.records)),
            "grounding_available": sum(bool(record["Grounding"].get("available")) for record in self.records),
            "notes": self.notes,
        }
        (self.output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "OrthoBench-VG unified record",
            "type": "object",
            "required": [
                "ID", "Task", "TaskName", "Dataset", "SourceID", "Image", "Question",
                "Options", "Answer", "AnswerType", "Grounding", "Metadata", "Source",
            ],
            "properties": {
                "ID": {"type": "string", "pattern": r"^OBVG-T[1-6]-[0-9]{5}$"},
                "Task": {"enum": ["T1", "T2", "T3", "T4", "T5", "T6"]},
                "TaskName": {"type": "string", "minLength": 1},
                "Dataset": {"type": "string", "minLength": 1},
                "SourceID": {"type": "string", "minLength": 1},
                "Image": {"type": ["string", "null"]},
                "Question": {"type": "string", "minLength": 1},
                "Options": {"type": ["array", "null"]},
                "Answer": {},
                "AnswerType": {"type": "string", "minLength": 1},
                "Grounding": {
                    "type": "object", "required": ["available", "type"],
                    "properties": {"available": {"type": "boolean"}, "type": {"type": ["string", "null"]}},
                    "additionalProperties": True,
                },
                "Metadata": {"type": "object"},
                "Source": {"type": "object"},
            },
            "additionalProperties": False,
        }
        (self.output / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    def run(self) -> None:
        self.build_t1()
        self.build_t2_t3()
        self.build_t4()
        self.build_t5()
        self.build_t6()
        self.write_outputs()


def main() -> None:
    global DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=os.environ.get("ORTHOBENCH_SOURCE_ROOT"),
                        help="folder containing MURA/, GRAZPEDWRI/, OAI-KL/, VerSe/ and RSNA-BoneAge/")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.source_root is None:
        parser.error("set --source-root or ORTHOBENCH_SOURCE_ROOT")
    DATA_ROOT = Path(args.source_root).resolve()
    builder = Builder(args.output.resolve(), force=args.force)
    builder.run()
    print(json.dumps(json.loads((builder.output / "audit.json").read_text(encoding="utf-8")), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
