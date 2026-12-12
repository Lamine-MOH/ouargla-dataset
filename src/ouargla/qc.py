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
) -> dict:
    """Run structural checks and write JSON and Markdown reports."""
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release directory not found: {release_dir}")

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

    missing_images = sum(
        1
        for row in scans
        if row.get("crop_dir") and not (release_dir / row["crop_dir"]).is_dir()
    )
    checks.append(
        _check(
            "scans.images_present",
            "error" if missing_images else "ok",
            f"{missing_images} missing crop directories",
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
    labelled = sum(1 for row in links if row.get("diagnosis_norm"))
    checks.append(
        _check(
            "links.coverage",
            "ok",
            f"{linked}/{len(links)} linked, {labelled} with labels",
        )
    )
    checks.append(
        _check(
            "diagnoses.labels",
            "ok",
            json.dumps(Counter(row.get("label", "") for row in diagnoses)),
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
