import csv
import json
import shutil

from ouargla.assemble import run_assemble


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _build_deid(root):
    labels = {1: "glaucoma", 2: "glaucoma", 3: "glaucoma", 4: "dr", 5: "dr", 6: "dr"}
    patients = []
    visits = []
    diagnoses = []
    scans = []
    links = []

    for index in range(1, 7):
        patient_id = f"p{index}"
        day = f"2024-01-0{index}"
        visit_id = f"{patient_id}|{day}|CONSULTA|0000"
        image_id = f"img{index}"

        patients.append(
            {
                "patient_id": patient_id,
                "sex": "U" if index == 6 else "M",
                "birth_year": "1970",
                "collection": "2026.01",
                "release_tier": "internal",
            }
        )
        visits.append(
            {
                "visit_id": visit_id,
                "patient_id": patient_id,
                "date": day,
                "iop_od": "14" if index in {1, 2} else "",
            }
        )
        diagnoses.append(
            {
                "visit_id": visit_id,
                "patient_id": patient_id,
                "date": day,
                "label": labels[index],
                "diagnosis_raw": "test",
                "source": "test",
            }
        )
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
                "crop_dir": f"images/{image_id}",
                "release_tier": "internal",
            }
        )
        links.append(
            {
                "image_id": image_id,
                "patient_id": patient_id,
                "eye": "OD",
                "scan_date": day,
                "visit_id": visit_id,
                "visit_date": day,
                "delta_days": "0",
                "diagnosis_norm": labels[index],
                "linked": "True",
            }
        )

        image_dir = root / "images" / image_id
        image_dir.mkdir(parents=True)
        (image_dir / "HD-B-scans.png").write_bytes(b"image")

    _write(
        root / "patients.csv",
        ["patient_id", "sex", "birth_year", "collection", "release_tier"],
        patients,
    )
    _write(
        root / "visits.csv",
        ["visit_id", "patient_id", "date", "iop_od"],
        visits,
    )
    _write(
        root / "diagnoses.csv",
        ["visit_id", "patient_id", "date", "label", "diagnosis_raw", "source"],
        diagnoses,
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
        ],
        links,
    )
    return root


def test_run_assemble(tmp_path):
    deid = _build_deid(tmp_path / "deid")
    output = tmp_path / "release"

    summary = run_assemble(
        deid,
        output,
        "v0.1",
        snapshot="2026-12-11",
        tier="internal",
        seed=7,
        val_fraction=0.34,
        test_fraction=0.34,
        parquet=True,
    )

    assert summary["patients"] == 6
    for name in [
        "patients.csv",
        "visits.csv",
        "diagnoses.csv",
        "scans.csv",
        "links.csv",
        "splits.csv",
        "datasheet.md",
        "croissant.json",
        "release.json",
        "checksums.sha256",
    ]:
        assert (output / name).exists()
    assert (output / "patients.parquet").exists()
    assert (output / "images" / "img1" / "HD-B-scans.png").exists()

    splits = _read(output / "splits.csv")
    assert len(splits) == 6
    assert len({row["patient_id"] for row in splits}) == 6
    assert {row["split"] for row in splits} == {"train", "val", "test"}

    by_id = {row["patient_id"]: row for row in splits}
    assert by_id["p1"]["stratum"] == "glaucoma"
    assert by_id["p4"]["stratum"] == "dr"
    assert by_id["p1"]["primary_label"] == "glaucoma"
    assert by_id["p1"]["label_set"] == "glaucoma"
    assert by_id["p1"]["latest_image_id"] == "img1"
    assert by_id["p1"]["eligible_multilabel"] == "True"
    assert by_id["p1"]["eligible_singlelabel"] == "True"

    checksums = (output / "checksums.sha256").read_text()
    assert "patients.csv" in checksums
    assert "images/img1/HD-B-scans.png" in checksums

    release = json.loads((output / "release.json").read_text())
    assert release["version"] == "v0.1"
    assert release["counts"]["patients"] == 6

    datasheet = (output / "datasheet.md").read_text()
    assert "Release: v0.1" in datasheet
    assert "Release tier: internal" in datasheet
    assert (
        "Sex is unknown for 16.7% of patients and IOP is present for 33.3% "
        "of visits (OD)."
    ) in datasheet
    assert "49%" not in datasheet
    assert "consent" not in datasheet.lower()

    croissant = json.loads((output / "croissant.json").read_text())
    assert croissant["@type"] == "sc:Dataset"
    assert any(
        entry.get("name") == "images"
        for entry in croissant["distribution"]
    )


def test_run_assemble_images_root_and_metadata_only(tmp_path):
    deid = _build_deid(tmp_path / "deid")
    shutil.rmtree(deid / "images")

    crops = tmp_path / "crops"
    for index in range(1, 7):
        image_dir = crops / f"img{index}"
        image_dir.mkdir(parents=True)
        (image_dir / "HD-B-scans.png").write_bytes(b"image")

    output = tmp_path / "release"
    summary = run_assemble(
        deid,
        output,
        "v0.1",
        images_root=crops,
        val_fraction=0.34,
        test_fraction=0.34,
    )
    assert summary["images"] == 6
    assert (output / "images" / "img1" / "HD-B-scans.png").exists()
    release = json.loads((output / "release.json").read_text())
    assert release["images_included"] is True
    assert release["coverage"]["scans_with_images"] == 6

    meta_output = tmp_path / "release_meta"
    meta_summary = run_assemble(
        deid,
        meta_output,
        "v0.1",
        metadata_only=True,
        val_fraction=0.34,
        test_fraction=0.34,
    )
    assert meta_summary["images"] == 0
    meta_release = json.loads((meta_output / "release.json").read_text())
    assert meta_release["images_included"] is False
