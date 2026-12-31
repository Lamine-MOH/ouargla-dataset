"""Assemble a validated dataset release from de-identified tables."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import date as date_cls
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

TABLES = ["patients", "visits", "diagnoses", "scans", "links"]
LABEL_PRIORITY = [
    "glaucoma",
    "glaucoma_suspect",
    "ocular_hypertension",
    "dr_pdr",
    "dr_npdr",
    "dr",
    "dme",
    "amd",
    "cataract",
    "other_retinal",
    "normal",
]


class Patient(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    sex: str = ""
    birth_year: str = ""
    collection: str = ""
    release_tier: str = "internal"


class Visit(BaseModel):
    model_config = ConfigDict(extra="ignore")

    visit_id: str
    patient_id: str
    date: str = ""

    @field_validator("date")
    @classmethod
    def _valid_date(cls, value: str) -> str:
        if not value:
            return value
        date_cls.fromisoformat(value)
        return value


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    visit_id: str
    patient_id: str
    label: str = ""


class Scan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    image_id: str
    patient_id: str
    collection: str = ""
    crop_dir: str = ""


class Link(BaseModel):
    model_config = ConfigDict(extra="ignore")

    image_id: str
    patient_id: str


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _validate(rows: list[dict], model: type[BaseModel], name: str) -> None:
    invalid = 0
    for row in rows:
        try:
            model.model_validate(row)
        except ValidationError:
            invalid += 1
    if invalid:
        raise ValueError(f"{name}: {invalid} invalid rows")


def _patient_labels(diagnoses: list[dict]) -> dict[str, set[str]]:
    present: dict[str, set[str]] = defaultdict(set)
    for row in diagnoses:
        label = row.get("label", "")
        if label:
            present[row["patient_id"]].add(label)
    return present


def _primary_labels(diagnoses: list[dict]) -> dict[str, str]:
    present = _patient_labels(diagnoses)
    labels = {}
    for patient_id, found in present.items():
        labels[patient_id] = next(
            (label for label in LABEL_PRIORITY if label in found),
            "unlabeled",
        )
    return labels


def _rare_labels(
    labels_by_patient: dict[str, set[str]], minimum: int = 3
) -> set[str]:
    counts = Counter(
        label for labels in labels_by_patient.values() for label in labels
    )
    return {label for label, count in counts.items() if count < minimum}


def _desired_counts(
    counts: Counter, val_fraction: float, test_fraction: float
) -> dict[str, dict[str, int]]:
    desired: dict[str, dict[str, int]] = {}
    for label, total in counts.items():
        if total < 3:
            desired[label] = {"train": total, "val": 0, "test": 0}
            continue
        n_test = max(1, round(total * test_fraction))
        n_val = max(1, round(total * val_fraction))
        while n_test + n_val >= total and (n_test > 0 or n_val > 0):
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        desired[label] = {
            "train": total - n_test - n_val,
            "val": n_val,
            "test": n_test,
        }
    return desired


def _assign_splits_multilabel(
    labels_by_patient: dict[str, set[str]],
    patient_ids: list[str],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, str]:
    ids = sorted(patient_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    ids.sort(key=lambda pid: (-len(labels_by_patient.get(pid, set())), pid))

    label_counts = Counter(
        label for labels in labels_by_patient.values() for label in labels
    )
    desired = _desired_counts(label_counts, val_fraction, test_fraction)
    rare = {
        label for label, count in label_counts.items() if count < 3
    }

    total = len(ids)
    n_val = round(total * val_fraction)
    n_test = round(total * test_fraction)
    target = {
        "train": max(0, total - n_val - n_test),
        "val": n_val,
        "test": n_test,
    }
    current = {"train": Counter(), "val": Counter(), "test": Counter()}
    sizes = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}

    for patient_id in ids:
        labels = labels_by_patient.get(patient_id, set())
        if labels and labels <= rare:
            split = "train"
        else:
            available = [
                split
                for split in ("train", "val", "test")
                if sizes[split] < target[split]
            ] or ["train"]
            scores = {}
            for split in available:
                score = sum(
                    desired.get(label, {}).get(split, 0)
                    - current[split][label]
                    for label in labels
                )
                score += (target[split] - sizes[split]) / max(total, 1)
                scores[split] = score
            split = max(
                scores,
                key=lambda value: (
                    scores[value],
                    -("train", "val", "test").index(value),
                ),
            )
        assignment[patient_id] = split
        sizes[split] += 1
        for label in labels:
            current[split][label] += 1

    for split in ("test", "val"):
        if target[split] > 0 and sizes[split] == 0:
            candidates = [
                patient_id
                for patient_id, assigned in assignment.items()
                if assigned == "train"
                and not (
                    labels_by_patient.get(patient_id)
                    and labels_by_patient[patient_id] <= rare
                )
            ]
            if candidates:
                patient_id = candidates[-1]
                assignment[patient_id] = split
                sizes["train"] -= 1
                sizes[split] += 1
    return assignment


def _latest_images(scans: list[dict]) -> dict[str, str]:
    latest: dict[str, tuple[tuple[str, str], str]] = {}
    for row in scans:
        if not row.get("crop_dir"):
            continue
        patient_id = row["patient_id"]
        key = (row.get("scan_date", ""), row["image_id"])
        if patient_id not in latest or key > latest[patient_id][0]:
            latest[patient_id] = (key, row["image_id"])
    return {patient_id: value[1] for patient_id, value in latest.items()}


def _checksums(root: Path) -> Path:
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "checksums.sha256":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}")
    target = root / "checksums.sha256"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _counter_lines(counter: Counter) -> str:
    return "\n".join(
        f"- `{key}`: {value}" for key, value in counter.most_common()
    )


def _split_lines(counter: Counter) -> str:
    return "\n".join(
        f"- {key}: {value}" for key, value in sorted(counter.items())
    )


def _percent_text(count: int, total: int) -> str:
    if not total:
        return "0.0%"
    return f"{100 * count / total:.1f}%"


def _datasheet(
    version: str,
    snapshot: str,
    tier: str,
    counts: dict,
    stats: dict,
) -> str:
    coverage = stats["coverage"]
    label_counts = stats["label_counts"]
    split_counts = stats["split_counts"]
    scan_labels = stats["scan_labels"]
    patient_labels = stats["patient_labels"]
    split_scan_counts = stats["split_scan_counts"]
    split_task_counts = stats["split_task_counts"]
    rare_labels = stats["rare_labels"]
    window = stats["link_window_days"]
    window_line = f"{window} days" if window is not None else "not recorded"
    sex_unknown_pct = stats["sex_unknown_pct"]
    iop_present_pct = stats["iop_present_pct"]
    rare_line = ", ".join(f"`{label}`" for label in rare_labels) or "none"
    image_line = (
        f"{coverage['images']} crop directories"
        if coverage["images_included"]
        else "not included"
    )
    snapshot_line = snapshot or "not recorded"
    limitations_line = (
        f"- Sex is unknown for {sex_unknown_pct} of patients and IOP is "
        f"present for {iop_present_pct} of visits (OD)."
    )
    return f"""# Ouargla Dataset Datasheet

## Version

- Release: {version}
- Snapshot: {snapshot_line}
- Release tier: {tier}

## Motivation

Ophthalmology imaging dataset collected at the Algeria-Cuba Friendship
Specialized Ophthalmology Hospital (EHO Ouargla), Algeria. The release supports
research on OCT report classification and related tasks.

## Composition

- Patients: {counts['patients']}
- Visits: {counts['visits']}
- Diagnoses: {counts['diagnoses']}
- Scans: {counts['scans']}
- Links: {counts['links']}
- Images: {image_line}
- Scans with images: {coverage['scans_with_images']}
- Labelled scans: {coverage['labelled_scans']}
- Scans with image and label: {coverage['image_label_scans']}
- Patients with image and label: {coverage['patients_image_label']}

Diagnosis-level labels (multi-label; counts sum to diagnoses, not patients):

{_counter_lines(label_counts)}

## Tasks

### Scan-level multi-label

- Label unit: scan.
- Labels: linked visit diagnosis at the scan date.
- Link window: {window_line}.
- Eligible scans: {stats['scan_eligible_scans']}.
- Eligible patients: {stats['scan_eligible_patients']}.
- Split scan counts:

{_split_lines(split_scan_counts)}

- Scan label counts:

{_counter_lines(scan_labels)}

### Patient-level single-label

- Label unit: patient.
- Label: highest-priority diagnosis across visits.
- Input scan: latest scan with crops for each eligible patient.
- Eligible patients: {stats['patient_eligible_patients']}.
- Split patient counts:

{_split_lines(split_task_counts)}

- Primary label counts:

{_counter_lines(patient_labels)}

Rare labels with fewer than 3 patients: {rare_line}.

## Splits

Patient-level, shared by both tasks. No patient appears in more than one split.

{_split_lines(split_counts)}

## Collection

- Source: EHO Ouargla, Algeria.
- Imaging: Optovue OCT report screenshots.
- Clinical labels: extracted from hospital records.

## Preprocessing

- OCR of report headers for scan metadata.
- Region crops for SLO, thickness map, thickness graph, and B-scans.
- Diagnosis normalisation to a fixed label set.
- De-identification: salted patient hashes; direct identifiers removed.

## Uses

- Scan-level multi-label disease classification.
- Glaucoma detection.
- DR detection.
- Patient-level single-label classification as a secondary view.

Staging of DR into proliferative and non-proliferative classes is limited by the
number of NPDR scans. There are no image-quality labels and no healthy controls.

Not intended for clinical diagnosis.

## Distribution

- Release tier: {tier}.
- License and access terms are announced with the release.
- Only de-identified data is included.

## Maintenance

- Releases are versioned snapshots.
- Later collections produce new versions with a changelog.

## Limitations

- Labels are derived from free-text records and are noisy.
- Imaging comes from report screenshots, not raw OCT volumes.
- Glaucoma severity is not available.
- Not every scan has a nearby labelled visit.
{limitations_line}
- Rare labels, small NPDR support, and unlabeled patients limit some tasks.
- Missing values are reported in the QC report.
"""


def _croissant(
    version: str,
    description: str,
    counts: dict,
    columns: dict[str, list[str]],
    split_columns: list[str],
    images_included: bool,
) -> dict:
    files = []
    for table in TABLES:
        files.append(
            {
                "@type": "sc:FileObject",
                "name": f"{table}.csv",
                "contentUrl": f"{table}.csv",
                "encodingFormat": "text/csv",
            }
        )
    for name in ["splits.csv", "release.json", "datasheet.md", "checksums.sha256"]:
        files.append(
            {
                "@type": "sc:FileObject",
                "name": name,
                "contentUrl": name,
                "encodingFormat": (
                    "text/csv"
                    if name.endswith(".csv")
                    else "application/json"
                    if name.endswith(".json")
                    else "text/markdown"
                    if name.endswith(".md")
                    else "text/plain"
                ),
            }
        )
    if images_included:
        files.append(
            {
                "@type": "cr:FileSet",
                "name": "images",
                "description": "De-identified OCT report crops.",
                "includes": "images/**",
                "encodingFormat": "image/png",
            }
        )
    record_sets = [
        {
            "@type": "cr:RecordSet",
            "name": table,
            "field": [
                {"@type": "cr:Field", "name": name} for name in columns[table]
            ],
        }
        for table in TABLES
    ]
    record_sets.append(
        {
            "@type": "cr:RecordSet",
            "name": "splits",
            "field": [
                {"@type": "cr:Field", "name": name} for name in split_columns
            ],
        }
    )
    return {
        "@context": {
            "@vocab": "https://schema.org/",
            "sc": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
        },
        "@type": "sc:Dataset",
        "name": "Ouargla Dataset",
        "description": description,
        "version": version,
        "license": "License to be determined",
        "datePublished": date_cls.today().isoformat(),
        "distribution": files,
        "recordSet": record_sets,
        "size": counts,
    }


def run_assemble(
    deid_dir: Path,
    output_dir: Path,
    version: str,
    snapshot: str = "",
    tier: str = "internal",
    seed: int = 42,
    val_fraction: float = 0.1,
    test_fraction: float = 0.2,
    parquet: bool = False,
    copy_images: bool = True,
    images_root: Path | None = None,
    metadata_only: bool = False,
    link_window_days: int | None = None,
) -> dict:
    """Validate de-identified tables and build a release package."""
    if not deid_dir.is_dir():
        raise FileNotFoundError(f"de-identified directory not found: {deid_dir}")
    for table in TABLES:
        if not (deid_dir / f"{table}.csv").is_file():
            raise FileNotFoundError(f"missing table: {deid_dir / f'{table}.csv'}")

    patients = _read_csv(deid_dir / "patients.csv")
    visits = _read_csv(deid_dir / "visits.csv")
    diagnoses = _read_csv(deid_dir / "diagnoses.csv")
    scans = _read_csv(deid_dir / "scans.csv")
    links = _read_csv(deid_dir / "links.csv")

    _validate(patients, Patient, "patients")
    _validate(visits, Visit, "visits")
    _validate(diagnoses, Diagnosis, "diagnoses")
    _validate(scans, Scan, "scans")
    _validate(links, Link, "links")

    patient_ids = [row["patient_id"] for row in patients]
    labels_by_patient = _patient_labels(diagnoses)
    primary = _primary_labels(diagnoses)
    for patient_id in patient_ids:
        primary.setdefault(patient_id, "unlabeled")
    primary_counts = Counter(
        label for label in primary.values() if label != "unlabeled"
    )
    rare_primary = {
        label for label, count in primary_counts.items() if count < 3
    }
    rare = _rare_labels(labels_by_patient) | rare_primary
    assignment = _assign_splits_multilabel(
        labels_by_patient, patient_ids, seed, val_fraction, test_fraction
    )
    for patient_id in patient_ids:
        if primary[patient_id] in rare_primary:
            assignment[patient_id] = "train"

    scans_with_image = {
        row["image_id"] for row in scans if row.get("crop_dir")
    }
    link_by_image = {row["image_id"]: row for row in links}
    image_label_ids = {
        image_id
        for image_id in scans_with_image
        if link_by_image.get(image_id, {}).get("diagnosis_norm")
    }
    image_label_patients = {
        row["patient_id"]
        for row in scans
        if row["image_id"] in image_label_ids
    }
    latest = _latest_images(scans)
    eligible_multilabel = {
        patient_id
        for patient_id in patient_ids
        if patient_id in image_label_patients
    }
    eligible_singlelabel = {
        patient_id
        for patient_id in patient_ids
        if primary[patient_id] != "unlabeled" and latest.get(patient_id)
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        shutil.copy2(deid_dir / f"{table}.csv", output_dir / f"{table}.csv")

    images_included = False
    images_copied = 0
    images_missing = 0
    if not metadata_only:
        if images_root is not None:
            for row in scans:
                if not row.get("crop_dir"):
                    continue
                source = Path(images_root) / row["image_id"]
                destination = output_dir / "images" / row["image_id"]
                if source.is_dir():
                    source_files = {
                        path.relative_to(source): path.stat().st_size
                        for path in source.rglob("*")
                        if path.is_file()
                    }
                    destination_files = (
                        {
                            path.relative_to(destination): path.stat().st_size
                            for path in destination.rglob("*")
                            if path.is_file()
                        }
                        if destination.is_dir()
                        else {}
                    )
                    if source_files != destination_files:
                        if destination.exists():
                            shutil.rmtree(destination)
                        shutil.copytree(source, destination)
                    images_copied += 1
                else:
                    images_missing += 1
            if images_copied == 0:
                raise ValueError(
                    "no images found under images_root; use --metadata-only"
                )
            images_included = True
        elif copy_images and (deid_dir / "images").is_dir():
            shutil.copytree(
                deid_dir / "images", output_dir / "images", dirs_exist_ok=True
            )
            images_copied = sum(
                1 for path in (output_dir / "images").iterdir() if path.is_dir()
            )
            images_included = images_copied > 0
        elif copy_images:
            raise ValueError(
                "images requested but no source found; "
                "use --images-root or --metadata-only"
            )

    split_rows = []
    for patient_id in sorted(patient_ids):
        labels = labels_by_patient.get(patient_id, set())
        split_rows.append(
            {
                "patient_id": patient_id,
                "split": assignment[patient_id],
                "stratum": primary[patient_id],
                "primary_label": primary[patient_id],
                "label_set": ";".join(sorted(labels)),
                "latest_image_id": latest.get(patient_id, ""),
                "eligible_multilabel": patient_id in eligible_multilabel,
                "eligible_singlelabel": patient_id in eligible_singlelabel,
                "rare": bool(labels & rare),
            }
        )
    _write_csv(
        output_dir / "splits.csv",
        [
            "patient_id",
            "split",
            "stratum",
            "primary_label",
            "label_set",
            "latest_image_id",
            "eligible_multilabel",
            "eligible_singlelabel",
            "rare",
        ],
        split_rows,
    )

    if parquet:
        import pandas as pd

        for name in [*TABLES, "splits"]:
            frame = pd.read_csv(output_dir / f"{name}.csv")
            frame.to_parquet(output_dir / f"{name}.parquet", index=False)

    scan_labels: Counter = Counter()
    for image_id in image_label_ids:
        for label in link_by_image[image_id]["diagnosis_norm"].split(";"):
            label = label.strip()
            if label:
                scan_labels[label] += 1
    patient_labels = Counter(
        primary[patient_id] for patient_id in eligible_singlelabel
    )
    label_counts = Counter(row.get("label", "") for row in diagnoses)
    split_counts = Counter(assignment.values())
    split_scan_counts = Counter(
        assignment[row["patient_id"]]
        for row in scans
        if row["image_id"] in image_label_ids
    )
    split_task_counts = Counter(
        assignment[patient_id] for patient_id in eligible_singlelabel
    )

    counts = {
        "patients": len(patients),
        "visits": len(visits),
        "diagnoses": len(diagnoses),
        "scans": len(scans),
        "links": len(links),
    }
    coverage = {
        "images_included": images_included,
        "images": images_copied,
        "images_missing": images_missing,
        "scans_with_images": len(scans_with_image),
        "labelled_scans": sum(
            1 for row in links if row.get("diagnosis_norm")
        ),
        "image_label_scans": len(image_label_ids),
        "patients_image_label": len(image_label_patients),
    }
    sex_unknown = sum(
        1
        for row in patients
        if (row.get("sex") or "").strip().upper() not in {"M", "F"}
    )
    iop_present = sum(
        1 for row in visits if (row.get("iop_od") or "").strip()
    )
    stats = {
        "coverage": coverage,
        "label_counts": label_counts,
        "split_counts": split_counts,
        "scan_labels": scan_labels,
        "patient_labels": patient_labels,
        "split_scan_counts": split_scan_counts,
        "split_task_counts": split_task_counts,
        "rare_labels": sorted(rare),
        "link_window_days": link_window_days,
        "scan_eligible_scans": len(image_label_ids),
        "scan_eligible_patients": len(eligible_multilabel),
        "patient_eligible_patients": len(eligible_singlelabel),
        "sex_unknown_pct": _percent_text(sex_unknown, len(patients)),
        "iop_present_pct": _percent_text(iop_present, len(visits)),
    }

    description = (
        "OCT report and clinical label dataset from EHO Ouargla, Algeria."
    )
    columns = {
        "patients": list(patients[0].keys()) if patients else [],
        "visits": list(visits[0].keys()) if visits else [],
        "diagnoses": list(diagnoses[0].keys()) if diagnoses else [],
        "scans": list(scans[0].keys()) if scans else [],
        "links": list(links[0].keys()) if links else [],
    }
    split_columns = list(split_rows[0].keys()) if split_rows else []

    (output_dir / "datasheet.md").write_text(
        _datasheet(version, snapshot, tier, counts, stats),
        encoding="utf-8",
    )
    (output_dir / "croissant.json").write_text(
        json.dumps(
            _croissant(
                version,
                description,
                counts,
                columns,
                split_columns,
                images_included,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    release = {
        "version": version,
        "snapshot": snapshot,
        "release_tier": tier,
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "counts": counts,
        "coverage": coverage,
        "splits": dict(split_counts),
        "split_scan_counts": dict(split_scan_counts),
        "split_task_counts": dict(split_task_counts),
        "labels": dict(label_counts),
        "label_unit": "diagnosis",
        "scan_label_counts": dict(scan_labels),
        "patient_label_counts": dict(patient_labels),
        "rare_labels": sorted(rare),
        "tasks": {
            "scan_multilabel": {
                "label_unit": "scan",
                "eligible_scans": len(image_label_ids),
                "eligible_patients": len(eligible_multilabel),
                "label_counts": dict(scan_labels),
                "split_counts": dict(split_scan_counts),
            },
            "patient_singlelabel": {
                "label_unit": "patient",
                "eligible_patients": len(eligible_singlelabel),
                "label_counts": dict(patient_labels),
                "split_counts": dict(split_task_counts),
                "inputs": "latest scan with crops",
            },
        },
        "link_window_days": link_window_days,
        "images_included": images_included,
        "created": date_cls.today().isoformat(),
    }
    (output_dir / "release.json").write_text(
        json.dumps(release, indent=2) + "\n", encoding="utf-8"
    )
    _checksums(output_dir)

    return {
        "version": version,
        "tier": tier,
        **counts,
        "images": images_copied,
        "images_included": images_included,
        "scans_with_images": len(scans_with_image),
        "image_label_scans": len(image_label_ids),
        "patient_eligible": len(eligible_singlelabel),
        "output_dir": str(output_dir),
    }
