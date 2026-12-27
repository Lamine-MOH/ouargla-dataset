import csv
import json

import pytest

from ouargla.benchmark import TARGET_LABELS
from ouargla.benchmark_eval import run_constant_baseline


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_manifest(tmp_path):
    fields = [
        "patient_id",
        "image_id",
        "split",
        "primary_label",
        "labels",
        "image_files",
        *TARGET_LABELS,
    ]
    rows = [
        ("p1", "s1", "train", "glaucoma", "glaucoma", {"glaucoma": 1}),
        ("p2", "s2", "train", "glaucoma", "glaucoma", {"glaucoma": 1}),
        ("p3", "s3", "train", "dme", "dme", {"dme": 1}),
        ("p4", "s4", "val", "glaucoma", "glaucoma", {"glaucoma": 1}),
        ("p5", "s5", "test", "dme", "dme", {"dme": 1}),
        ("p6", "s6", "test", "glaucoma", "glaucoma", {"glaucoma": 1}),
    ]
    output = []
    for patient, image, split, primary, labels, targets in rows:
        row = {
            "patient_id": patient,
            "image_id": image,
            "split": split,
            "primary_label": primary,
            "labels": labels,
            "image_files": f"images/{image}/HD-B-scans.png",
        }
        for label in TARGET_LABELS:
            row[label] = targets.get(label, 0)
        output.append(row)
    manifest = tmp_path / "manifest.csv"
    _write(manifest, fields, output)
    return manifest


def test_constant_multilabel(tmp_path):
    manifest = _build_manifest(tmp_path)
    release = tmp_path / "release"
    release.mkdir()
    (release / "release.json").write_text(
        json.dumps({"version": "v1.1", "snapshot": "2026-12-11"}) + "\n"
    )

    summary = run_constant_baseline(
        manifest,
        release,
        tmp_path / "results",
        "scan_multilabel",
        "image_bscan",
        n_boot=10,
    )
    assert summary["version"] == "v1.1"
    assert summary["predictions"] == 2
    output = (
        tmp_path
        / "results"
        / "v1.1"
        / "scan_multilabel"
        / "image_bscan"
        / "constant"
        / "seed0"
    )
    assert (output / "metrics.json").is_file()
    assert (output / "predictions.csv").is_file()
    with (output / "predictions.csv").open(encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 2
    assert all(row["split"] == "test" for row in predictions)
    report = json.loads((output / "metrics.json").read_text())
    assert report["task"] == "scan_multilabel"
    assert report["metrics"]["test"]["per_label"]["glaucoma"]["support"] == 1


def test_constant_singlelabel(tmp_path):
    manifest = _build_manifest(tmp_path)
    release = tmp_path / "release"
    release.mkdir()
    (release / "release.json").write_text(
        json.dumps({"version": "v1.1", "snapshot": "2026-12-11"}) + "\n"
    )

    summary = run_constant_baseline(
        manifest,
        release,
        tmp_path / "results",
        "patient_singlelabel",
        "metadata_only",
        n_boot=10,
    )
    assert summary["predictions"] == 2
    output = (
        tmp_path
        / "results"
        / "v1.1"
        / "patient_singlelabel"
        / "metadata_only"
        / "constant"
        / "seed0"
    )
    report = json.loads((output / "metrics.json").read_text())
    assert report["metrics"]["test"]["accuracy"] in {0.5, 1.0}


def test_missing_manifest_rejected(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "release.json").write_text(json.dumps({"version": "v1.1"}) + "\n")
    with pytest.raises(FileNotFoundError):
        run_constant_baseline(
            tmp_path / "missing.csv",
            release,
            tmp_path / "results",
            "scan_multilabel",
            "image_bscan",
        )
