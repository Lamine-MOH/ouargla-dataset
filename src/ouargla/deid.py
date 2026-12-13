"""De-identify clinical and imaging tables for release."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

SALT_ENV = "OUARGLA_DEID_SALT"
REDACTION = "[redacted]"
PHONE_PATTERN = re.compile(r"\b0\d[\s\d]{7,}\b")
LONG_DIGITS = re.compile(r"\b\d{8,}\b")

PATIENT_FIELDS = [
    "patient_id",
    "sex",
    "birth_year",
    "collection",
    "release_tier",
]
VISIT_FIELDS = [
    "visit_id",
    "patient_id",
    "date",
    "time",
    "event_type",
    "diagnosis_raw",
    "diagnosis_norm",
    "conduct",
    "iop_od",
    "iop_os",
    "source",
    "release_tier",
]
DIAGNOSIS_FIELDS = [
    "visit_id",
    "patient_id",
    "date",
    "diagnosis_raw",
    "label",
    "source",
    "release_tier",
]
SCAN_FIELDS = [
    "image_id",
    "report_id",
    "patient_id",
    "collection",
    "eye",
    "layout",
    "setting",
    "scan_date",
    "scan_time",
    "ssi",
    "focus",
    "axial",
    "n_crops",
    "crop_dir",
    "release_tier",
]
LINK_FIELDS = [
    "image_id",
    "patient_id",
    "eye",
    "scan_date",
    "visit_id",
    "visit_date",
    "delta_days",
    "diagnosis_norm",
    "linked",
    "has_label",
    "link_status",
    "release_tier",
]


def get_salt(env_name: str = SALT_ENV) -> str:
    """Read the de-identification salt from the environment."""
    salt = os.environ.get(env_name, "")
    if not salt:
        raise ValueError(
            f"{env_name} is not set; de-identification requires a private salt"
        )
    return salt


def make_hasher(salt: str) -> Callable[[str], str]:
    """Return a deterministic salted hasher for identifiers."""

    def hash_id(value: str) -> str:
        return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]

    return hash_id


def scrub_text(value: str) -> tuple[str, int]:
    """Replace phone-like and long digit sequences with a redaction marker."""
    if not value:
        return value, 0
    cleaned, phones = PHONE_PATTERN.subn(REDACTION, value)
    cleaned, digits = LONG_DIGITS.subn(REDACTION, cleaned)
    return cleaned, phones + digits


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _remap_visit_id(old: str, patient_id: str, hash_id: Callable[[str], str]) -> str:
    return hash_id(f"{patient_id}|{old}")


def run_deid(
    clinical_dir: Path,
    imaging_path: Path,
    links_path: Path,
    output_dir: Path,
    tier: str = "internal",
    salt: str | None = None,
    salt_env: str = SALT_ENV,
    copy_crops: bool = False,
    crops_root: Path | None = None,
) -> dict:
    """Write de-identified tables and optionally copy crops."""
    if tier not in {"public", "internal"}:
        raise ValueError(f"unknown release tier: {tier}")
    salt = salt or get_salt(salt_env)
    hash_id = make_hasher(salt)

    if not clinical_dir.is_dir():
        raise FileNotFoundError(f"clinical directory not found: {clinical_dir}")
    if not imaging_path.is_file():
        raise FileNotFoundError(f"scans not found: {imaging_path}")

    patients = _read_csv(clinical_dir / "patients.csv")
    visits = _read_csv(clinical_dir / "visits.csv")
    diagnoses = _read_csv(clinical_dir / "diagnoses.csv")
    scans = _read_csv(imaging_path)
    links = _read_csv(links_path) if links_path.is_file() else []

    patient_ids = {row["patient_id"] for row in patients}
    patient_ids |= {row["patient_id"] for row in visits}
    patient_ids |= {row["patient_id"] for row in scans}
    patient_ids |= {row["patient_id"] for row in links}
    patient_map = {patient_id: hash_id(patient_id) for patient_id in patient_ids}

    visit_map: dict[str, str] = {}
    for row in visits:
        old = row["visit_id"]
        visit_map[old] = _remap_visit_id(
            old, patient_map[row["patient_id"]], hash_id
        )

    redactions = 0
    deid_patients = [
        {
            "patient_id": patient_map[row["patient_id"]],
            "sex": row.get("sex", ""),
            "birth_year": row.get("birth_year", ""),
            "collection": row.get("collection", ""),
            "release_tier": tier,
        }
        for row in patients
    ]

    deid_visits = []
    for row in visits:
        diagnosis, first = scrub_text(row.get("diagnosis_raw", ""))
        conduct, second = scrub_text(row.get("conduct", ""))
        redactions += first + second
        deid_visits.append(
            {
                "visit_id": visit_map[row["visit_id"]],
                "patient_id": patient_map[row["patient_id"]],
                "date": row.get("date", ""),
                "time": row.get("time", ""),
                "event_type": row.get("event_type", ""),
                "diagnosis_raw": diagnosis,
                "diagnosis_norm": row.get("diagnosis_norm", ""),
                "conduct": conduct,
                "iop_od": row.get("iop_od", ""),
                "iop_os": row.get("iop_os", ""),
                "source": row.get("source", ""),
                "release_tier": tier,
            }
        )

    deid_diagnoses = []
    for row in diagnoses:
        diagnosis, count = scrub_text(row.get("diagnosis_raw", ""))
        redactions += count
        deid_diagnoses.append(
            {
                "visit_id": visit_map.get(row["visit_id"], ""),
                "patient_id": patient_map.get(row["patient_id"], ""),
                "date": row.get("date", ""),
                "diagnosis_raw": diagnosis,
                "label": row.get("label", ""),
                "source": row.get("source", ""),
                "release_tier": tier,
            }
        )

    deid_scans = []
    copied = 0
    missing_crops = 0
    for row in scans:
        crop_dir = row.get("crop_dir", "")
        release_crop_dir = f"images/{row['image_id']}" if crop_dir else ""
        if copy_crops and crop_dir:
            candidates = [Path(crop_dir)]
            if crops_root is not None:
                candidates.extend(
                    [crops_root / crop_dir, crops_root / Path(crop_dir).name]
                )
            source = next(
                (candidate for candidate in candidates if candidate.is_dir()),
                None,
            )
            if source is None:
                missing_crops += 1
            else:
                destination = output_dir / release_crop_dir
                destination.mkdir(parents=True, exist_ok=True)
                for item in source.iterdir():
                    if item.is_file():
                        shutil.copy2(item, destination / item.name)
                        copied += 1
        deid_scans.append(
            {
                "image_id": row["image_id"],
                "report_id": row.get("report_id", ""),
                "patient_id": patient_map[row["patient_id"]],
                "collection": row.get("collection", ""),
                "eye": row.get("eye", ""),
                "layout": row.get("layout", ""),
                "setting": row.get("setting", ""),
                "scan_date": row.get("scan_date", ""),
                "scan_time": row.get("scan_time", ""),
                "ssi": row.get("ssi", ""),
                "focus": row.get("focus", ""),
                "axial": row.get("axial", ""),
                "n_crops": row.get("n_crops", ""),
                "crop_dir": release_crop_dir,
                "release_tier": tier,
            }
        )

    deid_links = []
    for row in links:
        has_label = row.get("has_label", "")
        if has_label == "":
            has_label = bool(row.get("diagnosis_norm", ""))
        link_status = row.get("link_status", "")
        if not link_status:
            if str(row.get("linked", "")).lower() != "true":
                link_status = "unlinked"
            else:
                link_status = (
                    "linked_labelled" if has_label else "linked_unlabelled"
                )
        deid_links.append(
            {
                "image_id": row.get("image_id", ""),
                "patient_id": patient_map.get(row["patient_id"], ""),
                "eye": row.get("eye", ""),
                "scan_date": row.get("scan_date", ""),
                "visit_id": visit_map.get(row.get("visit_id", ""), ""),
                "visit_date": row.get("visit_date", ""),
                "delta_days": row.get("delta_days", ""),
                "diagnosis_norm": row.get("diagnosis_norm", ""),
                "linked": row.get("linked", ""),
                "has_label": has_label,
                "link_status": link_status,
                "release_tier": tier,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "patients.csv", PATIENT_FIELDS, deid_patients)
    _write_csv(output_dir / "visits.csv", VISIT_FIELDS, deid_visits)
    _write_csv(output_dir / "diagnoses.csv", DIAGNOSIS_FIELDS, deid_diagnoses)
    _write_csv(output_dir / "scans.csv", SCAN_FIELDS, deid_scans)
    _write_csv(output_dir / "links.csv", LINK_FIELDS, deid_links)

    summary = {
        "patients": len(deid_patients),
        "visits": len(deid_visits),
        "diagnoses": len(deid_diagnoses),
        "scans": len(deid_scans),
        "links": len(deid_links),
        "redactions": redactions,
        "copied_crops": copied,
        "missing_crops": missing_crops,
        "release_tier": tier,
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
