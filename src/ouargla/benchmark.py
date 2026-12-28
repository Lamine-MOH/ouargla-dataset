"""Export benchmark manifests from a frozen release.

This module prepares model-ready tables for the benchmark. It does not train
models. Each task and input track gets a CSV with image paths, labels, targets,
splits, and metadata.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

TASKS = ("scan_multilabel", "patient_singlelabel")
TRACKS = ("image_bscan", "image_multicrop", "metadata_only", "fusion")
IMAGE_TRACKS = {"image_bscan", "image_multicrop", "fusion"}
MULTICROP_ORDER = [
    "SLO-Fundus",
    "Thickness-Map",
    "Thickness-Graph",
    "HD-B-scans",
    "12-B-scans",
    "Reference-B-scans",
    "Comparison-Thickness",
]
TARGET_LABELS = [
    "glaucoma",
    "glaucoma_suspect",
    "ocular_hypertension",
    "dr_any",
    "dr_pdr",
    "dr_npdr",
    "dme",
    "amd",
    "cataract",
    "other_retinal",
]
METADATA_FIELDS = ["age", "sex", "ssi", "focus", "axial", "setting", "eye"]
OUTPUT_FIELDS = [
    "patient_id",
    "image_id",
    "split",
    "primary_label",
    "labels",
    "image_files",
    *METADATA_FIELDS,
    *TARGET_LABELS,
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _split_labels(value: str) -> list[str]:
    return [label.strip() for label in (value or "").split(";") if label.strip()]


def _targets(labels: list[str]) -> dict[str, int]:
    found = set(labels)
    return {
        "glaucoma": int("glaucoma" in found),
        "glaucoma_suspect": int("glaucoma_suspect" in found),
        "ocular_hypertension": int("ocular_hypertension" in found),
        "dr_any": int(bool(found & {"dr", "dr_pdr", "dr_npdr"})),
        "dr_pdr": int("dr_pdr" in found),
        "dr_npdr": int("dr_npdr" in found),
        "dme": int("dme" in found),
        "amd": int("amd" in found),
        "cataract": int("cataract" in found),
        "other_retinal": int("other_retinal" in found),
    }


def _metadata(scan: dict, patient: dict) -> dict:
    age = ""
    birth_year = (patient.get("birth_year") or "").strip()
    scan_date = (scan.get("scan_date") or "").strip()
    if birth_year.isdigit() and len(scan_date) >= 4 and scan_date[:4].isdigit():
        age = str(int(scan_date[:4]) - int(birth_year))
    return {
        "age": age,
        "sex": patient.get("sex", "") or "U",
        "ssi": scan.get("ssi", ""),
        "focus": scan.get("focus", ""),
        "axial": scan.get("axial", ""),
        "setting": scan.get("setting", ""),
        "eye": scan.get("eye", ""),
    }


def _crop_files(release_dir: Path, scan: dict, track: str) -> list[Path]:
    if track == "metadata_only":
        return []
    crop_dir = (scan.get("crop_dir") or "").strip()
    directory = (
        release_dir / crop_dir
        if crop_dir
        else release_dir / "images" / scan["image_id"]
    )
    if not directory.is_dir():
        return []
    if track == "image_bscan":
        path = directory / "HD-B-scans.png"
        return [path] if path.is_file() else []
    files = [path for path in directory.iterdir() if path.is_file()]
    order = {name: index for index, name in enumerate(MULTICROP_ORDER)}
    files.sort(key=lambda path: (order.get(path.stem, len(order)), path.name))
    return files


def _relative_files(release_dir: Path, files: list[Path]) -> str:
    return ";".join(path.relative_to(release_dir).as_posix() for path in files)


def _base_maps(release_dir: Path) -> tuple[dict, dict, dict]:
    release = _read_json(release_dir / "release.json")
    if not release:
        raise ValueError(f"release metadata missing: {release_dir / 'release.json'}")
    patients = {
        row["patient_id"]: row
        for row in _read_csv(release_dir / "patients.csv")
    }
    scans = {
        row["image_id"]: row for row in _read_csv(release_dir / "scans.csv")
    }
    links = {
        row["image_id"]: row for row in _read_csv(release_dir / "links.csv")
    }
    return patients, scans, links


def build_rows(
    release_dir: Path,
    task: str,
    track: str,
    split: str | None = None,
) -> list[dict]:
    """Build benchmark rows for one task and track."""
    if task not in TASKS:
        raise ValueError(f"unknown task: {task}")
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    if split not in (None, "train", "val", "test"):
        raise ValueError(f"unknown split: {split}")

    patients, scans, links = _base_maps(release_dir)
    split_rows = _read_csv(release_dir / "splits.csv")
    split_map = {row["patient_id"]: row for row in split_rows}
    rows: list[dict] = []

    if task == "scan_multilabel":
        for image_id, scan in scans.items():
            link = links.get(image_id, {})
            if link.get("has_label", "").lower() != "true":
                continue
            labels = _split_labels(link.get("diagnosis_norm", ""))
            if not labels:
                continue
            patient = patients.get(scan["patient_id"])
            patient_split = split_map.get(scan["patient_id"])
            if patient is None or patient_split is None:
                continue
            if split and patient_split["split"] != split:
                continue
            if not (scan.get("crop_dir") or "").strip():
                continue
            files = _crop_files(release_dir, scan, track)
            if track in IMAGE_TRACKS and not files:
                continue
            rows.append(
                {
                    "patient_id": scan["patient_id"],
                    "image_id": image_id,
                    "split": patient_split["split"],
                    "primary_label": patient_split.get("primary_label", ""),
                    "labels": ";".join(labels),
                    "image_files": _relative_files(release_dir, files),
                    **_metadata(scan, patient),
                    **_targets(labels),
                }
            )
        return rows

    for patient_id, patient_split in split_map.items():
        if patient_split.get("eligible_singlelabel", "").lower() != "true":
            continue
        if split and patient_split["split"] != split:
            continue
        image_id = patient_split.get("latest_image_id", "")
        scan = scans.get(image_id)
        patient = patients.get(patient_id)
        if scan is None or patient is None:
            continue
        labels = _split_labels(patient_split.get("label_set", ""))
        files = _crop_files(release_dir, scan, track)
        if track in IMAGE_TRACKS and not files:
            continue
        rows.append(
            {
                "patient_id": patient_id,
                "image_id": image_id,
                "split": patient_split["split"],
                "primary_label": patient_split.get("primary_label", ""),
                "labels": ";".join(labels),
                "image_files": _relative_files(release_dir, files),
                **_metadata(scan, patient),
                **_targets(labels),
            }
        )
    return rows


def export_manifest(
    release_dir: Path,
    output_dir: Path,
    task: str,
    track: str,
    split: str | None = None,
) -> dict:
    """Write a benchmark manifest CSV and summary for one task and track."""
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release directory not found: {release_dir}")
    release = _read_json(release_dir / "release.json")
    rows = build_rows(release_dir, task, track, split=split)
    if not rows:
        raise ValueError(f"no rows for task={task} track={track} split={split}")

    target = output_dir / task / f"{track}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in OUTPUT_FIELDS})

    label_counts: Counter = Counter()
    for row in rows:
        for label in _split_labels(row["labels"]):
            label_counts[label] += 1
    metadata_missing = {
        field: sum(1 for row in rows if row.get(field, "") == "")
        for field in METADATA_FIELDS
    }
    summary = {
        "version": release.get("version", ""),
        "snapshot": release.get("snapshot", ""),
        "task": task,
        "track": track,
        "split": split,
        "rows": len(rows),
        "patients": len({row["patient_id"] for row in rows}),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "label_counts": dict(label_counts),
        "target_counts": {
            label: sum(int(row[label]) for row in rows)
            for label in TARGET_LABELS
        },
        "metadata_missing": metadata_missing,
        "manifest": target.as_posix(),
    }
    summary_path = target.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    summary["summary"] = summary_path.as_posix()
    return summary
