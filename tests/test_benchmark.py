import csv
import json

import pytest

from ouargla.benchmark import build_rows, export_manifest


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_release(root):
    root.mkdir(parents=True)
    (root / "release.json").write_text(
        json.dumps({"version": "v1.1", "snapshot": "2026-12-11"}) + "\n"
    )
    _write(
        root / "patients.csv",
        ["patient_id", "sex", "birth_year", "collection", "release_tier"],
        [
            {
                "patient_id": "p1",
                "sex": "M",
                "birth_year": "1990",
                "collection": "2026.01",
                "release_tier": "internal",
            },
            {
                "patient_id": "p2",
                "sex": "U",
                "birth_year": "",
                "collection": "2026.06",
                "release_tier": "internal",
            },
        ],
    )
    scans = []
    for image_id, patient_id, day, crop in (
        ("s1", "p1", "2020-01-01", "images/s1"),
        ("s2", "p2", "2021-02-02", "images/s2"),
        ("s3", "p2", "2021-03-03", "images/s3"),
    ):
        scans.append(
            {
                "image_id": image_id,
                "report_id": image_id,
                "patient_id": patient_id,
                "collection": "2026.01",
                "eye": "OD",
                "layout": "single",
                "setting": "macula-radial-12",
                "scan_date": day,
                "scan_time": "10:00",
                "ssi": "8",
                "focus": "0.0",
                "axial": "Gullstrand",
                "n_crops": "1",
                "crop_dir": crop,
                "release_tier": "internal",
            }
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
        scans,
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
            "has_label",
            "link_status",
            "release_tier",
        ],
        [
            {
                "image_id": "s1",
                "patient_id": "p1",
                "eye": "OD",
                "scan_date": "2020-01-01",
                "visit_id": "v1",
                "visit_date": "2020-01-01",
                "delta_days": "0",
                "diagnosis_norm": "glaucoma;dr_pdr",
                "linked": "True",
                "has_label": "True",
                "link_status": "linked_labelled",
                "release_tier": "internal",
            },
            {
                "image_id": "s2",
                "patient_id": "p2",
                "eye": "OD",
                "scan_date": "2021-02-02",
                "visit_id": "v2",
                "visit_date": "2021-02-02",
                "delta_days": "0",
                "diagnosis_norm": "dme",
                "linked": "True",
                "has_label": "True",
                "link_status": "linked_labelled",
                "release_tier": "internal",
            },
            {
                "image_id": "s3",
                "patient_id": "p2",
                "eye": "OD",
                "scan_date": "2021-03-03",
                "visit_id": "v3",
                "visit_date": "2021-03-03",
                "delta_days": "0",
                "diagnosis_norm": "amd",
                "linked": "True",
                "has_label": "True",
                "link_status": "linked_labelled",
                "release_tier": "internal",
            },
        ],
    )
    _write(
        root / "splits.csv",
        [
            "patient_id",
            "split",
            "stratum",
            "primary_label",
            "label_set",
            "latest_image_id",
            "eligible_multilabel",
            "eligible_singlelabel",
            "rare",
        ],
        [
            {
                "patient_id": "p1",
                "split": "train",
                "stratum": "glaucoma",
                "primary_label": "glaucoma",
                "label_set": "glaucoma;dr_pdr",
                "latest_image_id": "s1",
                "eligible_multilabel": "True",
                "eligible_singlelabel": "True",
                "rare": "False",
            },
            {
                "patient_id": "p2",
                "split": "test",
                "stratum": "dme",
                "primary_label": "dme",
                "label_set": "dme",
                "latest_image_id": "s2",
                "eligible_multilabel": "True",
                "eligible_singlelabel": "True",
                "rare": "False",
            },
        ],
    )
    for image_id, names in (
        ("s1", ["HD-B-scans.png", "SLO-Fundus.png"]),
        ("s2", ["HD-B-scans.png"]),
    ):
        directory = root / "images" / image_id
        directory.mkdir(parents=True)
        for name in names:
            (directory / name).write_bytes(b"image")
    (root / "images" / "s3").mkdir(parents=True)
    return root


def test_build_scan_tracks(tmp_path):
    release = _build_release(tmp_path / "release")

    bscan = build_rows(release, "scan_multilabel", "image_bscan")
    assert len(bscan) == 2
    assert {row["image_id"] for row in bscan} == {"s1", "s2"}
    first = next(row for row in bscan if row["image_id"] == "s1")
    assert first["image_files"] == "images/s1/HD-B-scans.png"
    assert first["age"] == "30"
    assert first["labels"] == "glaucoma;dr_pdr"
    assert first["dr_any"] == 1
    assert first["glaucoma"] == 1

    multicrop = build_rows(release, "scan_multilabel", "image_multicrop")
    first = next(row for row in multicrop if row["image_id"] == "s1")
    assert first["image_files"] == (
        "images/s1/SLO-Fundus.png;images/s1/HD-B-scans.png"
    )

    metadata = build_rows(release, "scan_multilabel", "metadata_only")
    assert len(metadata) == 3
    assert next(row for row in metadata if row["image_id"] == "s3")[
        "image_files"
    ] == ""


def test_build_patient_track(tmp_path):
    release = _build_release(tmp_path / "release")
    rows = build_rows(release, "patient_singlelabel", "image_bscan")
    assert len(rows) == 2
    first = next(row for row in rows if row["patient_id"] == "p1")
    assert first["image_id"] == "s1"
    assert first["primary_label"] == "glaucoma"
    assert first["labels"] == "glaucoma;dr_pdr"


def test_export_manifest(tmp_path):
    release = _build_release(tmp_path / "release")
    summary = export_manifest(
        release,
        tmp_path / "benchmark",
        "scan_multilabel",
        "image_bscan",
    )
    assert summary["version"] == "v1.1"
    assert summary["rows"] == 2
    assert summary["patients"] == 2
    assert summary["label_counts"]["glaucoma"] == 1
    assert summary["target_counts"]["dr_any"] == 1
    assert (tmp_path / "benchmark" / "scan_multilabel" / "image_bscan.csv").is_file()
    assert (
        tmp_path / "benchmark" / "scan_multilabel" / "image_bscan.summary.json"
    ).is_file()

    train = export_manifest(
        release,
        tmp_path / "benchmark_train",
        "scan_multilabel",
        "image_bscan",
        split="train",
    )
    assert train["rows"] == 1
    assert train["split"] == "train"


def test_unknown_task_rejected(tmp_path):
    release = _build_release(tmp_path / "release")
    with pytest.raises(ValueError):
        build_rows(release, "bogus", "image_bscan")
