"""Link imaging scans to clinical visits by patient and date."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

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
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError:
        return None


def link_scans(
    scans_path: Path,
    visits_path: Path,
    output_dir: Path,
    window_days: int = 7,
    require_label: bool = False,
) -> dict:
    """Attach the nearest visit to each scan, preferring labelled visits."""
    if not scans_path.is_file():
        raise FileNotFoundError(f"scans not found: {scans_path}")
    if not visits_path.is_file():
        raise FileNotFoundError(f"visits not found: {visits_path}")

    scans = _read_csv(scans_path)
    visits = _read_csv(visits_path)

    by_patient: dict[str, list[tuple[date, dict]]] = defaultdict(list)
    for visit in visits:
        visit_date = _parse_date(visit.get("date", ""))
        if visit_date is not None:
            by_patient[visit["patient_id"]].append((visit_date, visit))

    links = []
    for scan in scans:
        scan_date = _parse_date(scan.get("scan_date", ""))
        best_key = None
        best = None
        if scan_date is not None:
            for visit_date, visit in by_patient.get(scan["patient_id"], []):
                delta = abs((scan_date - visit_date).days)
                if delta > window_days:
                    continue
                has_label = bool(visit.get("diagnosis_norm"))
                if require_label and not has_label:
                    continue
                key = (0 if has_label else 1, delta, -visit_date.toordinal())
                if best_key is None or key < best_key:
                    best_key = key
                    best = (visit_date, visit, delta)

        if best is not None:
            visit_date, visit, delta = best
            has_label = bool(visit.get("diagnosis_norm"))
            links.append(
                {
                    "image_id": scan["image_id"],
                    "patient_id": scan["patient_id"],
                    "eye": scan.get("eye", ""),
                    "scan_date": scan.get("scan_date", ""),
                    "visit_id": visit["visit_id"],
                    "visit_date": visit_date.isoformat(),
                    "delta_days": delta,
                    "diagnosis_norm": visit.get("diagnosis_norm", ""),
                    "linked": True,
                    "has_label": has_label,
                    "link_status": (
                        "linked_labelled" if has_label else "linked_unlabelled"
                    ),
                }
            )
        else:
            links.append(
                {
                    "image_id": scan["image_id"],
                    "patient_id": scan["patient_id"],
                    "eye": scan.get("eye", ""),
                    "scan_date": scan.get("scan_date", ""),
                    "visit_id": "",
                    "visit_date": "",
                    "delta_days": "",
                    "diagnosis_norm": "",
                    "linked": False,
                    "has_label": False,
                    "link_status": "unlinked",
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "links.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LINK_FIELDS, lineterminator="\n")
        writer.writeheader()
        for link in links:
            writer.writerow({field: link.get(field, "") for field in LINK_FIELDS})

    linked = sum(1 for link in links if link["linked"])
    labelled = sum(1 for link in links if link["has_label"])
    summary = {
        "scans": len(links),
        "linked": linked,
        "unlinked": len(links) - linked,
        "labelled": labelled,
        "unlabelled_linked": linked - labelled,
        "window_days": window_days,
        "require_label": require_label,
        "output_dir": str(output_dir),
    }
    (output_dir / "link_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
