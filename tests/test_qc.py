import csv
import json

from ouargla.qc import run_qc


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_release(root):
    patients = [
        {
            "patient_id": "p1",
            "sex": "M",
            "birth_year": "1970",
            "collection": "2026.01",
            "release_tier": "internal",
        },
        {
            "patient_id": "p2",
            "sex": "F",
            "birth_year": "1980",
            "collection": "2026.01",
            "release_tier": "internal",
        },
    ]
    _write(
        root / "patients.csv",
        ["patient_id", "sex", "birth_year", "collection", "release_tier"],
        patients,
    )
    visits = [
        {"visit_id": "v1", "patient_id": "p1", "date": "2024-01-01"},
        {"visit_id": "v2", "patient_id": "p2", "date": "2024-01-02"},
    ]
    _write(root / "visits.csv", ["visit_id", "patient_id", "date"], visits)
    _write(
        root / "diagnoses.csv",
        ["visit_id", "patient_id", "date", "label", "diagnosis_raw", "source"],
        [
            {
                "visit_id": "v1",
                "patient_id": "p1",
                "date": "2024-01-01",
                "label": "glaucoma",
                "diagnosis_raw": "glaucoma",
                "source": "test",
            },
            {
                "visit_id": "v2",
                "patient_id": "p2",
                "date": "2024-01-02",
                "label": "dr",
                "diagnosis_raw": "dr",
                "source": "test",
            },
        ],
    )
    _write(
        root / "scans.csv",
        [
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
        ],
        [
            {
                "image_id": "s1",
                "report_id": "s1",
                "patient_id": "p1",
                "collection": "2026.01",
                "eye": "OD",
                "layout": "single",
                "setting": "macula-radial-12",
                "scan_date": "2024-01-01",
                "scan_time": "10:00",
                "ssi": "8",
                "focus": "0.0",
                "axial": "Gullstrand",
                "n_crops": "1",
                "crop_dir": "images/s1",
                "release_tier": "internal",
            },
            {
                "image_id": "s2",
                "report_id": "s2",
                "patient_id": "p2",
                "collection": "2026.01",
                "eye": "OS",
                "layout": "single",
                "setting": "macula-radial-12",
                "scan_date": "2024-01-02",
                "scan_time": "10:00",
                "ssi": "8",
                "focus": "0.0",
                "axial": "Gullstrand",
                "n_crops": "1",
                "crop_dir": "images/s2",
                "release_tier": "internal",
            },
        ],
    )
    _write(
        root / "links.csv",
        [
            "image_id",
            "patient_id",
            "eye",
            "scan_date",
            "visit_id",
            "visit_date",
            "delta_days",
            "diagnosis_norm",
            "linked",
        ],
        [
            {
                "image_id": "s1",
                "patient_id": "p1",
                "eye": "OD",
                "scan_date": "2024-01-01",
                "visit_id": "v1",
                "visit_date": "2024-01-01",
                "delta_days": "0",
                "diagnosis_norm": "glaucoma",
                "linked": "True",
            },
            {
                "image_id": "s2",
                "patient_id": "p2",
                "eye": "OS",
                "scan_date": "2024-01-02",
                "visit_id": "v2",
                "visit_date": "2024-01-02",
                "delta_days": "0",
                "diagnosis_norm": "dr",
                "linked": "True",
            },
        ],
    )
    _write(
        root / "splits.csv",
        ["patient_id", "split", "stratum"],
        [
            {"patient_id": "p1", "split": "train", "stratum": "glaucoma"},
            {"patient_id": "p2", "split": "test", "stratum": "dr"},
        ],
    )
    for image_id in ("s1", "s2"):
        image_dir = root / "images" / image_id
        image_dir.mkdir(parents=True)
        (image_dir / "HD-B-scans.png").write_bytes(b"image")
    return root


def test_run_qc_clean(tmp_path):
    release = _build_release(tmp_path / "release")
    output = tmp_path / "qc"

    summary = run_qc(release, output)

    assert summary["errors"] == 0
    report = json.loads((output / "qc_report.json").read_text())
    assert report["errors"] == 0
    assert (output / "qc_report.md").exists()


def test_run_qc_detects_split_overlap(tmp_path):
    release = _build_release(tmp_path / "release")
    _write(
        release / "splits.csv",
        ["patient_id", "split", "stratum"],
        [
            {"patient_id": "p1", "split": "train", "stratum": "glaucoma"},
            {"patient_id": "p1", "split": "test", "stratum": "glaucoma"},
        ],
    )

    summary = run_qc(release, tmp_path / "qc")

    assert summary["errors"] > 0
