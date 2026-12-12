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


def _primary_labels(diagnoses: list[dict]) -> dict[str, str]:
    present: dict[str, set[str]] = defaultdict(set)
    for row in diagnoses:
        label = row.get("label", "")
        if label in LABEL_PRIORITY:
            present[row["patient_id"]].add(label)
    labels = {}
    for patient_id, found in present.items():
        labels[patient_id] = next(
            label for label in LABEL_PRIORITY if label in found
        )
    return labels


def _merge_rare(strata: dict[str, str], minimum: int = 2) -> dict[str, str]:
    counts = Counter(strata.values())
    return {
        patient_id: (stratum if counts[stratum] >= minimum else "other")
        for patient_id, stratum in strata.items()
    }


def _assign_splits(
    strata: dict[str, str],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, str]:
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for patient_id, stratum in strata.items():
        groups[stratum].append(patient_id)

    assignment: dict[str, str] = {}
    for stratum in sorted(groups):
        patients = groups[stratum]
        rng.shuffle(patients)
        total = len(patients)
        n_test = int(round(total * test_fraction))
        n_val = int(round(total * val_fraction))
        if total < 3:
            n_test = 0
            n_val = 0
        else:
            n_test = max(1, n_test) if test_fraction > 0 else 0
            n_val = max(1, n_val) if val_fraction > 0 else 0
        while n_test + n_val >= total and (n_test > 0 or n_val > 0):
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        for index, patient_id in enumerate(patients):
            if index < n_test:
                assignment[patient_id] = "test"
            elif index < n_test + n_val:
                assignment[patient_id] = "val"
            else:
                assignment[patient_id] = "train"
    return assignment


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


def _datasheet(
    version: str,
    snapshot: str,
    tier: str,
    counts: dict,
    label_counts: Counter,
    split_counts: Counter,
) -> str:
    labels = "\n".join(
        f"- `{label}`: {count}" for label, count in label_counts.most_common()
    )
    splits = "\n".join(
        f"- {split}: {count}" for split, count in sorted(split_counts.items())
    )
    snapshot_line = snapshot or "not recorded"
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

Labels:

{labels}

Splits (patient-level):

{splits}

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

- Multi-label disease classification.
- DR proliferative / non-proliferative grading.
- Glaucoma detection.
- Image-quality classification.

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
"""


def _croissant(
    version: str,
    description: str,
    counts: dict,
    columns: dict[str, list[str]],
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
    files.append(
        {
            "@type": "sc:FileObject",
            "name": "splits.csv",
            "contentUrl": "splits.csv",
            "encodingFormat": "text/csv",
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

    strata = {
        row["patient_id"]: _primary_labels(diagnoses).get(
            row["patient_id"], "unlabeled"
        )
        for row in patients
    }
    strata = _merge_rare(strata)
    assignment = _assign_splits(strata, seed, val_fraction, test_fraction)

    output_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        shutil.copy2(deid_dir / f"{table}.csv", output_dir / f"{table}.csv")

    if copy_images and (deid_dir / "images").is_dir():
        shutil.copytree(
            deid_dir / "images", output_dir / "images", dirs_exist_ok=True
        )

    split_rows = [
        {
            "patient_id": patient_id,
            "split": assignment[patient_id],
            "stratum": strata[patient_id],
        }
        for patient_id in sorted(assignment)
    ]
    _write_csv(
        output_dir / "splits.csv",
        ["patient_id", "split", "stratum"],
        split_rows,
    )

    if parquet:
        import pandas as pd

        for name in [*TABLES, "splits"]:
            frame = pd.read_csv(output_dir / f"{name}.csv")
            frame.to_parquet(output_dir / f"{name}.parquet", index=False)

    counts = {
        "patients": len(patients),
        "visits": len(visits),
        "diagnoses": len(diagnoses),
        "scans": len(scans),
        "links": len(links),
    }
    label_counts = Counter(row.get("label", "") for row in diagnoses)
    split_counts = Counter(assignment.values())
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

    (output_dir / "datasheet.md").write_text(
        _datasheet(version, snapshot, tier, counts, label_counts, split_counts),
        encoding="utf-8",
    )
    (output_dir / "croissant.json").write_text(
        json.dumps(_croissant(version, description, counts, columns), indent=2)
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
        "splits": dict(split_counts),
        "labels": dict(label_counts),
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
        "output_dir": str(output_dir),
    }
