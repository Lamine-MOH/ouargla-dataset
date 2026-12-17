"""Resolve cross-collection patient aliases before linking and de-identification."""

from __future__ import annotations

import csv
from pathlib import Path

ALIAS_FIELDS = ("source_patient_id", "canonical_patient_id")


def load_patient_aliases(path: Path | None) -> dict[str, str]:
    """Load a private source-to-canonical patient alias table."""
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"patient aliases not found: {path}")

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [field for field in ALIAS_FIELDS if field not in fieldnames]
        if missing:
            raise ValueError(
                f"patient aliases missing columns: {', '.join(missing)}"
            )
        aliases: dict[str, str] = {}
        for row in reader:
            source = (row.get("source_patient_id") or "").strip()
            canonical = (row.get("canonical_patient_id") or "").strip()
            if not source or not canonical:
                raise ValueError("patient alias rows need both patient IDs")
            if source == canonical:
                continue
            if source in aliases and aliases[source] != canonical:
                raise ValueError(f"conflicting alias for patient: {source}")
            aliases[source] = canonical

    for source, canonical in aliases.items():
        if canonical in aliases and aliases[canonical] != canonical:
            raise ValueError(f"chained patient alias not allowed: {source}")
    return aliases


def canonical_patient_id(patient_id: str, aliases: dict[str, str]) -> str:
    """Return the canonical patient ID when an alias exists."""
    return aliases.get(patient_id, patient_id)
