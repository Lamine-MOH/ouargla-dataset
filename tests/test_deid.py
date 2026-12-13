import csv

import pytest

from ouargla.deid import get_salt, run_deid, scrub_text

PATIENT = "2026.01:DR:999"
VISIT = "2026.01:DR:999|2024-01-01|CONSULTA|0000"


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


def test_scrub_text():
    cleaned, count = scrub_text("call 0667 80 44 57 ref 0123456789")
    assert cleaned.count("[redacted]") == 2
    assert count == 2


def test_deid_requires_salt(monkeypatch, tmp_path):
    monkeypatch.delenv("OUARGLA_DEID_SALT", raising=False)
    with pytest.raises(ValueError):
        get_salt()


def test_run_deid(tmp_path):
    clinical = tmp_path / "clinical"
    _write(
        clinical / "patients.csv",
        [
            "patient_id",
            "collection",
            "service",
            "patient_folder",
            "sex",
            "birth_date",
            "birth_year",
            "region_raw",
        ],
        [
            {
                "patient_id": PATIENT,
                "collection": "2026.01",
                "service": "DR",
                "patient_folder": "999",
                "sex": "M",
                "birth_date": "1970-01-01",
                "birth_year": "1970",
                "region_raw": "OUARGLA",
            }
        ],
    )
    _write(
        clinical / "visits.csv",
        [
            "visit_id",
            "patient_id",
            "date",
            "time",
            "event_type",
            "doctor",
            "diagnosis_raw",
            "diagnosis_norm",
            "conduct",
            "iop_od",
            "iop_os",
            "source",
        ],
        [
            {
                "visit_id": VISIT,
                "patient_id": PATIENT,
                "date": "2024-01-01",
                "time": "09:00",
                "event_type": "CONSULTA",
                "doctor": "DR NAME",
                "diagnosis_raw": "RDP AO 0123456789",
                "diagnosis_norm": "dr;dr_pdr",
                "conduct": "call 0667 80 44 57",
                "iop_od": "14",
                "iop_os": "15",
                "source": "consultas",
            }
        ],
    )
    _write(
        clinical / "diagnoses.csv",
        ["visit_id", "patient_id", "date", "diagnosis_raw", "label", "source"],
        [
            {
                "visit_id": VISIT,
                "patient_id": PATIENT,
                "date": "2024-01-01",
                "diagnosis_raw": "RDP AO 0123456789",
                "label": "dr_pdr",
                "source": "consultas",
            }
        ],
    )

    crops = tmp_path / "crops" / "abc-OD"
    crops.mkdir(parents=True)
    (crops / "HD-B-scans.png").write_bytes(b"image")

    imaging = tmp_path / "imaging" / "scans.csv"
    _write(
        imaging,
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
            "ocr_engine",
            "status",
        ],
        [
            {
                "image_id": "abc-OD",
                "report_id": "abc",
                "patient_id": PATIENT,
                "collection": "2026.01",
                "eye": "OD",
                "layout": "both",
                "setting": "macula-radial-12",
                "scan_date": "2024-01-01",
                "scan_time": "09:00",
                "ssi": "8",
                "focus": "-5.0",
                "axial": "Gullstrand",
                "n_crops": "1",
                "crop_dir": str(crops),
                "ocr_engine": "rapidocr",
                "status": "ok",
            }
        ],
    )

    links = tmp_path / "links" / "links.csv"
    _write(
        links,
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
                "image_id": "abc-OD",
                "patient_id": PATIENT,
                "eye": "OD",
                "scan_date": "2024-01-01",
                "visit_id": VISIT,
                "visit_date": "2024-01-01",
                "delta_days": "0",
                "diagnosis_norm": "dr;dr_pdr",
                "linked": "True",
            }
        ],
    )

    output = tmp_path / "deid"
    summary = run_deid(
        clinical,
        imaging,
        links,
        output,
        tier="public",
        salt="test-salt",
        copy_crops=True,
    )

    assert summary["redactions"] >= 2
    assert summary["copied_crops"] == 1
    assert (output / "images" / "abc-OD" / "HD-B-scans.png").exists()

    patients = _read(output / "patients.csv")
    assert "patient_folder" not in patients[0]
    assert "region_raw" not in patients[0]
    assert "birth_date" not in patients[0]
    assert patients[0]["release_tier"] == "public"
    new_patient = patients[0]["patient_id"]
    assert len(new_patient) == 16
    assert new_patient != "999"

    visits = _read(output / "visits.csv")
    assert "doctor" not in visits[0]
    assert visits[0]["patient_id"] == new_patient
    new_visit = visits[0]["visit_id"]
    assert len(new_visit) == 16
    assert new_visit != VISIT
    assert "2024-01-01" not in new_visit
    assert "[redacted]" in visits[0]["diagnosis_raw"]
    assert "0123456789" not in visits[0]["diagnosis_raw"]
    assert "[redacted]" in visits[0]["conduct"]
    assert "0667" not in visits[0]["conduct"]
    assert visits[0]["release_tier"] == "public"

    diagnoses = _read(output / "diagnoses.csv")
    assert diagnoses[0]["visit_id"] == new_visit
    assert diagnoses[0]["patient_id"] == new_patient

    scans = _read(output / "scans.csv")
    assert scans[0]["patient_id"] == new_patient
    assert scans[0]["crop_dir"] == "images/abc-OD"
    assert "source_file" not in scans[0]

    deid_links = _read(output / "links.csv")
    assert deid_links[0]["patient_id"] == new_patient
    assert deid_links[0]["visit_id"] == new_visit
    assert deid_links[0]["release_tier"] == "public"
