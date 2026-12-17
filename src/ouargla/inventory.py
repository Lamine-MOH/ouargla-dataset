"""Build a manifest of the raw collection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

KNOWN_DIMENSIONS: dict[tuple[int, int], tuple[str, str]] = {
    (3165, 1856): ("optovue_oct", "optovue"),
    (1280, 978): ("topcon_oct", "topcon"),
    (2480, 3507): ("perimetry", "haag-streit"),
    (3000, 3000): ("fundus", ""),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SERVICE_NAMES = {"DR", "Glaucoma", "DR & Glaucoma"}


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_dimensions(width: int, height: int) -> tuple[str, str]:
    """Map image dimensions to (modality, device)."""
    known = KNOWN_DIMENSIONS.get((width, height))
    if known is not None:
        return known
    if height == 1230 and width < 1000:
        return ("scanned_record", "")
    return ("other", "")


def classify_file(path: Path) -> tuple[str, str, str]:
    """Return (modality, device, file_type) for a file."""
    suffix = path.suffix.lower()
    file_type = suffix.lstrip(".") if suffix else "none"

    if suffix in IMAGE_SUFFIXES:
        try:
            with Image.open(path) as image:
                width, height = image.size
        except (UnidentifiedImageError, OSError, ValueError):
            return ("other", "", file_type)
        modality, device = classify_dimensions(width, height)
        return (modality, device, file_type)

    if suffix in {".html", ".htm"}:
        return ("other", "", "html")
    if suffix == ".txt":
        return ("other", "", "txt")
    return ("other", "", file_type)


def split_location(relative: Path) -> tuple[str, str, str]:
    """Return (collection, service, patient_folder) from a relative path."""
    parts = relative.parts
    collection = parts[0] if parts else ""
    service = parts[1] if len(parts) >= 2 and parts[1] in SERVICE_NAMES else ""
    patient = parts[2] if len(parts) >= 3 and service else ""
    return collection, service, patient


def is_consent_path(relative: Path) -> bool:
    """Return True for files under a consent directory."""
    return any("consent" in part.lower() for part in relative.parts)


def build_manifest(raw_root: Path, snapshot: str) -> list[dict]:
    """Walk the raw directory and return one record per file."""
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_root}")

    records: list[dict] = []
    seen: dict[str, str] = {}

    paths = sorted(path for path in raw_root.rglob("*") if path.is_file())
    for path in paths:
        relative = path.relative_to(raw_root)
        relative_str = relative.as_posix()
        modality, device, file_type = classify_file(path)
        collection, service, patient = split_location(relative)
        if is_consent_path(relative):
            modality, device = "consent", ""
        sha256 = hash_file(path)

        duplicate_of = seen.get(sha256)
        if duplicate_of is None:
            seen[sha256] = relative_str

        records.append(
            {
                "sha256": sha256,
                "path": relative_str,
                "size_bytes": path.stat().st_size,
                "modality": modality,
                "device": device,
                "file_type": file_type,
                "collection": collection,
                "service": service,
                "patient_folder": patient,
                "collection_snapshot": snapshot,
                "duplicate_of": duplicate_of,
            }
        )

    return records


def write_manifest(records: list[dict], output_dir: Path, snapshot: str) -> Path:
    """Write records as JSONL and refresh latest.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{snapshot}.jsonl"
    lines = (json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    content = "".join(lines)
    target.write_text(content, encoding="utf-8")
    (output_dir / "latest.jsonl").write_text(content, encoding="utf-8")
    return target


def summarize(records: list[dict]) -> dict:
    """Return counts used for the run summary."""
    return {
        "files": len(records),
        "duplicates": sum(1 for record in records if record["duplicate_of"]),
        "modalities": dict(Counter(record["modality"] for record in records)),
    }


def run_inventory(raw_root: Path, snapshot: str, output_dir: Path) -> Path:
    """Build and write the manifest for a raw collection."""
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_root}")
    records = build_manifest(raw_root, snapshot)
    return write_manifest(records, output_dir, snapshot)
