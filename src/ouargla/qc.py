"""Quality checks for an assembled release."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

TABLES = ["patients", "visits", "diagnoses", "scans", "links", "splits"]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _duplicates(rows: list[dict], field: str) -> list[str]:
    counts = Counter(row.get(field, "") for row in rows)
    return [value for value, count in counts.items() if value and count > 1]


def _missing(rows: list[dict], field: str) -> int:
    return sum(1 for row in rows if not row.get(field, ""))


def _check(name: str, status: str, detail: str) -> dict:
    return {"check": name, "status": status, "detail": detail}


def _verify_checksums(root: Path) -> tuple[int, int]:
    target = root / "checksums.sha256"
    if not target.is_file():
        return 0, 1
    checked = 0
    failed = 0
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file():
            failed += 1
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != digest:
            failed += 1
    return checked, failed


def run_qc(
    release_dir: Path,
    output_dir: Path,
    verify_checksums: bool = False,
    metadata_only: bool = False,
) -> dict:
    """Run structural checks and write JSON and Markdown reports."""
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release directory not found: {release_dir}")

    release_meta = {}
    release_path = release_dir / "release.json"
    if release_path.is_file():
        release_meta = json.loads(release_path.read_text(encoding="utf-8"))

    tables: dict[str, list[dict]] = {}
    checks: list[dict] = []
    for table in TABLES:
        path = release_dir / f"{table}.csv"
        if not path.is_file():
            tables[table] = []
            checks.append(_check(f"{table}.exists", "error", "missing"))
            continue
        tables[table] = _read_csv(path)
        checks.append(_check(f"{table}.exists", "ok", str(len(tables[table]))))

    patients = tables["patients"]
    visits = tables["visits"]
    diagnoses = tables["diagnoses"]
    scans = tables["scans"]
    links = tables["links"]
    splits = tables["splits"]
    patient_ids = {row["patient_id"] for row in patients}
    visit_ids = {row["visit_id"] for row in visits}

    for table, rows, field in [
        ("patients", patients, "patient_id"),
        ("visits", visits, "visit_id"),
        ("scans", scans, "image_id"),
        ("links", links, "image_id"),
    ]:
        duplicates = _duplicates(rows, field)
        checks.append(
            _check(
                f"{table}.unique_{field}",
                "error" if duplicates else "ok",
                f"{len(duplicates)} duplicates",
            )
        )

    for table, rows in [
        ("visits", visits),
        ("diagnoses", diagnoses),
        ("scans", scans),
        ("links", links),
    ]:
        missing = sum(1 for row in rows if row.get("patient_id") not in patient_ids)
        checks.append(
            _check(
                f"{table}.patient_fk",
                "error" if missing else "ok",
                f"{missing} unknown patient_id",
            )
        )

    for table, rows in [("diagnoses", diagnoses), ("links", links)]:
        missing = sum(
            1
            for row in rows
            if row.get("visit_id") and row["visit_id"] not in visit_ids
        )
        checks.append(
            _check(
                f"{table}.visit_fk",
                "error" if missing else "ok",
                f"{missing} unknown visit_id",
            )
        )

    split_patients = [row.get("patient_id", "") for row in splits]
    split_duplicates = _duplicates(splits, "patient_id")
    missing_splits = patient_ids - set(split_patients)
    extra_splits = set(split_patients) - patient_ids
    split_status = "ok"
    if split_duplicates or missing_splits or extra_splits:
        split_status = "error"
    checks.append(
        _check(
            "splits.coverage",
            split_status,
            f"{len(split_duplicates)} duplicates, "
            f"{len(missing_splits)} patients missing, "
            f"{len(extra_splits)} unknown patients",
        )
    )

    crop_rows = [row for row in scans if row.get("crop_dir")]
    missing_images = sum(
        1 for row in crop_rows if not (release_dir / row["crop_dir"]).is_dir()
    )
    images_expected = not metadata_only and release_meta.get(
        "images_included", True
    )
    checks.append(
        _check(
            "scans.images_present",
            "error" if images_expected and missing_images else "ok",
            f"{missing_images} missing crop directories",
        )
    )
    checks.append(
        _check(
            "scans.image_coverage",
            "warn"
            if len(crop_rows) < len(scans) or missing_images
            else "ok",
            f"{len(crop_rows)}/{len(scans)} scans with crop directories, "
            f"{missing_images} missing",
        )
    )

    blank_crops = 0
    checked_crops = 0
    for row in crop_rows:
        directory = release_dir / row["crop_dir"]
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file():
                checked_crops += 1
                if path.stat().st_size < 5000:
                    blank_crops += 1
    checks.append(
        _check(
            "scans.blank_crops",
            "warn" if blank_crops else "ok",
            f"{blank_crops} files under 5 KB out of {checked_crops}",
        )
    )

    if "images_included" in release_meta:
        checks.append(
            _check(
                "release.images_included",
                "ok" if release_meta["images_included"] or metadata_only else "warn",
                str(release_meta["images_included"]),
            )
        )

    for table, rows in tables.items():
        if not rows:
            continue
        missing = {
            field: _missing(rows, field)
            for field in rows[0]
            if _missing(rows, field)
        }
        checks.append(
            _check(
                f"{table}.missing_values",
                "warn" if missing else "ok",
                json.dumps(missing),
            )
        )

    linked = sum(1 for row in links if row.get("linked", "").lower() == "true")
    labelled = sum(
        1
        for row in links
        if row.get("diagnosis_norm")
        or row.get("has_label", "").lower() == "true"
    )
    image_ids = {row["image_id"] for row in crop_rows}
    image_label = sum(
        1
        for row in links
        if row["image_id"] in image_ids
        and (
            row.get("diagnosis_norm")
            or row.get("has_label", "").lower() == "true"
        )
    )
    label_ratio = labelled / len(links) if links else 1.0
    checks.append(
        _check(
            "links.coverage",
            "warn" if label_ratio < 0.8 else "ok",
            f"{linked}/{len(links)} linked, {labelled} with labels, "
            f"{image_label} with image and label",
        )
    )
    checks.append(
        _check(
            "diagnoses.labels",
            "ok",
            json.dumps(Counter(row.get("label", "") for row in diagnoses)),
        )
    )

    eligible_multilabel = sum(
        1
        for row in splits
        if row.get("eligible_multilabel", "").lower() == "true"
    )
    eligible_singlelabel = sum(
        1
        for row in splits
        if row.get("eligible_singlelabel", "").lower() == "true"
    )
    missing_latest = sum(
        1
        for row in splits
        if row.get("eligible_singlelabel", "").lower() == "true"
        and not row.get("latest_image_id")
    )
    checks.append(
        _check(
            "splits.eligibility",
            "error" if missing_latest else "ok",
            f"multilabel={eligible_multilabel}, "
            f"singlelabel={eligible_singlelabel}, "
            f"missing latest image={missing_latest}",
        )
    )

    patient_labels: dict[str, set[str]] = {}
    for row in diagnoses:
        label = row.get("label", "")
        if label:
            patient_labels.setdefault(row["patient_id"], set()).add(label)
    split_of = {row["patient_id"]: row.get("split", "") for row in splits}
    support: dict[str, Counter] = {}
    for patient_id, labels in patient_labels.items():
        split = split_of.get(patient_id, "")
        for label in labels:
            support.setdefault(label, Counter())[split] += 1
    weak = {
        label: dict(counts)
        for label, counts in support.items()
        if sum(counts.values()) >= 3 and counts.get("train", 0) == 0
    }
    checks.append(
        _check(
            "splits.label_support",
            "warn" if weak else "ok",
            json.dumps(weak),
        )
    )

    if verify_checksums:
        checked, failed = _verify_checksums(release_dir)
        checks.append(
            _check(
                "checksums.verified",
                "error" if failed else "ok",
                f"{checked} checked, {failed} failed",
            )
        )

    errors = sum(1 for check in checks if check["status"] == "error")
    warnings = sum(1 for check in checks if check["status"] == "warn")
    report = {
        "release_dir": str(release_dir),
        "errors": errors,
        "warnings": warnings,
        "counts": {table: len(rows) for table, rows in tables.items()},
        "coverage": release_meta.get("coverage", {}),
        "checks": checks,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qc_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# QC Report",
        "",
        f"- Errors: {errors}",
        f"- Warnings: {warnings}",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    lines += [
        f"| {check['check']} | {check['status']} | {check['detail']} |"
        for check in checks
    ]
    (output_dir / "qc_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return {
        "errors": errors,
        "warnings": warnings,
        "output_dir": str(output_dir),
    }
