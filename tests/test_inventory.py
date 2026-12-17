import json
from pathlib import Path

from ouargla.inventory import (
    classify_dimensions,
    classify_file,
    is_consent_path,
    run_inventory,
    split_location,
)


def test_classify_dimensions_known():
    assert classify_dimensions(3165, 1856) == ("optovue_oct", "optovue")
    assert classify_dimensions(1280, 978) == ("topcon_oct", "topcon")
    assert classify_dimensions(2480, 3507) == ("perimetry", "haag-streit")
    assert classify_dimensions(3000, 3000) == ("fundus", "")


def test_classify_dimensions_scanned():
    assert classify_dimensions(880, 1230) == ("scanned_record", "")
    assert classify_dimensions(100, 100) == ("other", "")


def test_classify_file_html(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<html></html>", encoding="utf-8")
    assert classify_file(path) == ("other", "", "html")


def test_run_inventory_manifest(tmp_path):
    raw = tmp_path / "raw" / "2026.01" / "DR" / "12345"
    raw.mkdir(parents=True)
    (raw / "info.txt").write_text("demo", encoding="utf-8")
    (raw / "page.html").write_text("<html></html>", encoding="utf-8")
    (raw / "a.jpg").write_bytes(b"same-bytes")
    (raw / "b.jpg").write_bytes(b"same-bytes")

    output_dir = tmp_path / "manifest"
    target = run_inventory(tmp_path / "raw", "2026-12-11", output_dir)

    records = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(records) == 4
    assert (output_dir / "latest.jsonl").exists()

    first = next(r for r in records if r["path"].endswith("a.jpg"))
    second = next(r for r in records if r["path"].endswith("b.jpg"))
    assert first["duplicate_of"] is None
    assert second["duplicate_of"] == first["path"]
    assert first["collection"] == "2026.01"
    assert first["service"] == "DR"
    assert first["patient_folder"] == "12345"
    assert first["sha256"] == second["sha256"]


def test_split_location_supports_combined_service():
    assert split_location(Path("2026.12.16/DR & Glaucoma/42/info.txt")) == (
        "2026.12.16",
        "DR & Glaucoma",
        "42",
    )


def test_consent_paths_flagged():
    assert is_consent_path(Path("Consents/c1.pdf"))
    assert not is_consent_path(Path("2026.01/DR/1/a.jpg"))


def test_consent_manifest(tmp_path):
    consent = tmp_path / "raw" / "Consents"
    consent.mkdir(parents=True)
    (consent / "c1.pdf").write_bytes(b"%PDF-1.4")

    output_dir = tmp_path / "manifest"
    target = run_inventory(tmp_path / "raw", "s", output_dir)

    record = json.loads(target.read_text().splitlines()[0])
    assert record["modality"] == "consent"
    assert record["collection"] == "Consents"
