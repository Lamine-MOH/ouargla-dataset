import csv
import json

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
                "sex": "M",
                "birth_year": "1970",
                "collection": "2026.01",
                "release_tier": "internal",
            }
        )
        visits.append(
            {"visit_id": visit_id, "patient_id": patient_id, "date": day}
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
        ["visit_id", "patient_id", "date"],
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

    strata = {row["patient_id"]: row["stratum"] for row in splits}
    assert strata["p1"] == "glaucoma"
    assert strata["p4"] == "dr"

    checksums = (output / "checksums.sha256").read_text()
    assert "patients.csv" in checksums
    assert "images/img1/HD-B-scans.png" in checksums

    release = json.loads((output / "release.json").read_text())
    assert release["version"] == "v0.1"
    assert release["counts"]["patients"] == 6

    datasheet = (output / "datasheet.md").read_text()
    assert "Release: v0.1" in datasheet
    assert "Release tier: internal" in datasheet

    croissant = json.loads((output / "croissant.json").read_text())
    assert croissant["@type"] == "sc:Dataset"
