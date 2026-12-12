import cv2
import numpy as np

from ouargla import imaging
from ouargla.imaging import (
    canonical_setting,
    crop_regions,
    parse_header,
    process_report,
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

    monkeypatch.setattr(imaging, "_cached_backend", lambda name: FakeBackend())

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
