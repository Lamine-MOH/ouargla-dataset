import csv
import json
import logging

import cv2
import numpy as np

from ouargla import imaging
from ouargla.imaging import (
    _cached_backend,
    canonical_setting,
    crop_regions,
    parse_header,
    process_report,
    run_imaging,
    select_reports,
)

BOTH_TOKENS = [
    "RetinaScan",
    "OCT Setting:MACULA RADIAL 12( 6,0mm[1024] )",
    "Eye:Both",
    "Both",
    "S/N",
    "Version( F/S)",
    "Date",
    "IOS",
    "SSI",
    "SLO",
    "Focus[D]",
    "Axial[mm]",
    "R",
    "640795",
    "10201/1.10.00",
    "26/07/202312:03:55",
    "8/10",
    "-5,00",
    "Gullstrand",
    "L",
    "640795",
    "10201/1.10.00",
    "26/07/202312:04:50",
    "10/10",
    "-3,00",
    "Gullstrand",
]

SINGLE_TOKENS = [
    "OCT Setting:MACULA RADIAL 12( 6,0mm[1024] )",
    "Eye:L",
    "S/N",
    "640795",
    "10201/1.10.00",
    "23/02/202610:41:34",
    "10/10",
    "+0,00",
    "Gullstrand",
]


def test_canonical_setting():
    assert canonical_setting("MACULA RADIAL 12(6,0mm)") == "macula-radial-12"
    assert canonical_setting("MACULA LINE(12mm)") == "macula-line"
    assert canonical_setting("MACULA MAP X-Y") == "macula-map-X-Y"
    assert canonical_setting("unknown") == ""


def test_parse_header_both():
    header = parse_header(BOTH_TOKENS)
    assert header["setting"] == "macula-radial-12"
    assert header["eye"] == "both"
    assert header["layout"] == "both"
    assert set(header["rows"]) == {"OD", "OS"}

    od = header["rows"]["OD"]
    os = header["rows"]["OS"]
    assert od["serial_number"] == "640795"
    assert od["scan_date"] == "2023-07-26"
    assert od["scan_time"] == "12:03:55"
    assert od["ssi"] == 8
    assert od["focus"] == -5.0
    assert od["axial"] == "Gullstrand"
    assert os["scan_time"] == "12:04:50"
    assert os["ssi"] == 10
    assert os["focus"] == -3.0


def test_parse_header_single():
    header = parse_header(SINGLE_TOKENS)
    assert header["eye"] == "left"
    assert header["layout"] == "single"
    assert set(header["rows"]) == {"OS"}
    assert header["rows"]["OS"]["scan_date"] == "2026-02-23"


def test_select_reports_skips_duplicates():
    records = [
        {
            "modality": "optovue_oct",
            "device": "optovue",
            "duplicate_of": None,
            "path": "a",
        },
        {
            "modality": "optovue_oct",
            "device": "optovue",
            "duplicate_of": "a",
            "path": "b",
        },
        {
            "modality": "perimetry",
            "device": "haag-streit",
            "duplicate_of": None,
            "path": "c",
        },
    ]
    selected = select_reports(records, "optovue")
    assert [record["path"] for record in selected] == ["a"]


def test_crop_regions(tmp_path):
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    templates = {
        "settings": {"s": {"single": {"OD": {"region": [0.1, 0.1, 0.5, 0.5]}}}}
    }
    paths = crop_regions(image, "s", "single", "OD", templates, tmp_path)
    assert len(paths) == 1
    crop = cv2.imread(str(paths[0]))
    assert crop.shape[0] == 48
    assert crop.shape[1] == 80


def test_process_report(tmp_path, monkeypatch):
    class FakeBackend:
        name = "fake"

        def read(self, image):
            return [(text, 1.0) for text in BOTH_TOKENS]

    monkeypatch.setattr(
        imaging, "_cached_backend", lambda name, gpu=False: FakeBackend()
    )

    raw_root = tmp_path / "raw"
    image_dir = raw_root / "2026.01" / "DR" / "1"
    image_dir.mkdir(parents=True)
    cv2.imwrite(str(image_dir / "a.jpg"), np.zeros((120, 200, 3), dtype=np.uint8))

    report = {
        "sha256": "a" * 64,
        "path": "2026.01/DR/1/a.jpg",
        "collection": "2026.01",
        "service": "DR",
        "patient_folder": "1",
    }
    templates = {
        "settings": {
            "macula-radial-12": {
                "both": {
                    "shared": {},
                    "OD": {"region": [0.1, 0.1, 0.3, 0.3]},
                    "OS": {"region": [0.6, 0.1, 0.8, 0.3]},
                }
            }
        }
    }

    records = process_report(
        report, raw_root, templates, "fake", tmp_path / "imaging"
    )
    assert len(records) == 2
    assert {record["eye"] for record in records} == {"OD", "OS"}
    assert all(record["status"] == "ok" for record in records)
    assert all(record["n_crops"] == 1 for record in records)
    assert all(record["setting"] == "macula-radial-12" for record in records)
    assert all(
        record["crop_dir"].startswith("crops/") for record in records
    )


class FakeBackend:
    name = "rapidocr"

    def read(self, image):
        return [(text, 1.0) for text in SINGLE_TOKENS]


def _build_imaging_case(tmp_path):
    raw = tmp_path / "raw"
    image_dir = raw / "2026.01" / "DR" / "1"
    image_dir.mkdir(parents=True)
    cv2.imwrite(
        str(image_dir / "a.jpg"), np.zeros((120, 200, 3), dtype=np.uint8)
    )
    cv2.imwrite(
        str(image_dir / "b.jpg"), np.zeros((120, 200, 3), dtype=np.uint8)
    )

    manifest = tmp_path / "manifest.jsonl"
    records = []
    for name, digest in (("a.jpg", "a" * 64), ("b.jpg", "b" * 64)):
        records.append(
            {
                "sha256": digest,
                "path": f"2026.01/DR/1/{name}",
                "collection": "2026.01",
                "service": "DR",
                "patient_folder": "1",
                "modality": "optovue_oct",
                "device": "optovue",
                "duplicate_of": None,
            }
        )
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    templates = tmp_path / "templates.json"
    templates.write_text(
        json.dumps(
            {
                "settings": {
                    "macula-radial-12": {
                        "single": {"OS": {"region": [0.1, 0.1, 0.5, 0.5]}}
                    }
                }
            }
        )
    )
    return raw, manifest, templates


def _use_fake_backend(monkeypatch):
    monkeypatch.setattr(
        imaging,
        "resolve_backend_name",
        lambda name, gpu=False: "rapidocr",
    )
    monkeypatch.setattr(
        imaging, "_cached_backend", lambda name, gpu=False: FakeBackend()
    )


def test_cached_backend_includes_gpu(monkeypatch):
    calls = []

    def fake_get(name, gpu=False):
        calls.append((name, gpu))
        return object()

    monkeypatch.setattr(imaging, "get_backend", fake_get)
    imaging._BACKENDS.clear()
    _cached_backend("rapidocr", False)
    _cached_backend("rapidocr", True)
    imaging._BACKENDS.clear()
    assert calls == [("rapidocr", False), ("rapidocr", True)]


def test_run_imaging_resume(tmp_path, monkeypatch):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)
    output = tmp_path / "imaging"

    first = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=1,
        progress=False,
    )
    assert first["reports"] == 1
    assert first["reports_completed"] == 1
    assert first["scans"] == 1
    assert (output / "scans.jsonl").exists()

    second = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=2,
        resume=True,
        progress=False,
    )
    assert second["reports"] == 2
    assert second["reports_skipped"] == 1
    assert second["reports_completed"] == 1
    assert second["scans"] == 2

    with (output / "scans.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_run_imaging_offset(tmp_path, monkeypatch):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)
    output = tmp_path / "imaging"

    summary = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        offset=1,
        limit=1,
        progress=False,
    )
    assert summary["reports"] == 1
    assert summary["scans"] == 1

    with (output / "scans.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["source_file"].endswith("b.jpg")


def test_run_imaging_retries_failures_on_resume(tmp_path, monkeypatch):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)
    original_worker = imaging._worker
    state = {"fail": True}

    def flaky(task):
        if state["fail"] and task[0]["path"].endswith("b.jpg"):
            raise RuntimeError("boom")
        return original_worker(task)

    monkeypatch.setattr(imaging, "_worker", flaky)
    output = tmp_path / "imaging"

    first = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=2,
        progress=False,
    )
    assert first["reports_completed"] == 1
    assert first["failed"] == 1
    assert first["scans"] == 1

    state["fail"] = False
    second = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=2,
        resume=True,
        progress=False,
    )
    assert second["reports_skipped"] == 1
    assert second["reports_completed"] == 1
    assert second["failed"] == 0
    assert second["scans"] == 2


def test_run_imaging_redo_no_template(tmp_path, monkeypatch):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)
    templates.write_text(
        json.dumps(
            {
                "settings": {
                    "macula-radial-12": {"single": {"OS": {}}}
                }
            }
        )
    )
    output = tmp_path / "imaging"

    first = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=1,
        progress=False,
    )
    assert first["statuses"] == {"no_template": 1}

    templates.write_text(
        json.dumps(
            {
                "settings": {
                    "macula-radial-12": {
                        "single": {"OS": {"region": [0.1, 0.1, 0.5, 0.5]}}
                    }
                }
            }
        )
    )
    second = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=1,
        resume=True,
        redo_no_template=True,
        progress=False,
    )
    assert second["reports_completed"] == 1
    assert second["statuses"] == {"ok": 1}
    with (output / "scans.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["status"] == "ok"
    assert rows[0]["crop_dir"].startswith("crops/")


def test_run_imaging_patient_alias(tmp_path, monkeypatch):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)
    aliases = tmp_path / "aliases.csv"
    aliases.write_text(
        "source_patient_id,canonical_patient_id\n"
        "2026.01:DR:1,2026.06:DR:1\n"
    )
    output = tmp_path / "imaging"
    summary = run_imaging(
        raw,
        manifest,
        output,
        templates,
        ocr_name="rapidocr",
        limit=1,
        progress=False,
        patient_aliases=aliases,
    )
    assert summary["scans"] == 1
    with (output / "scans.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["patient_id"] == "2026.06:DR:1"
    assert rows[0]["collection"] == "2026.01"


def test_run_imaging_logs_start_and_end(tmp_path, monkeypatch, caplog):
    raw, manifest, templates = _build_imaging_case(tmp_path)
    _use_fake_backend(monkeypatch)

    with caplog.at_level(logging.INFO, logger="ouargla.imaging"):
        run_imaging(
            raw,
            manifest,
            tmp_path / "imaging",
            templates,
            ocr_name="rapidocr",
            limit=1,
            progress=False,
        )

    assert "imaging start" in caplog.text
    assert "imaging done" in caplog.text
