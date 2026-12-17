import csv
import json

from ouargla.clinical import (
    parse_archivo_html,
    parse_consultas_html,
    parse_date,
    parse_info_txt,
    run_clinical,
)

CONSULTAS_HTML = """
<table><tbody>
<tr><th>DATE</th><th>TYPE</th><th>MEDECIN</th><th>DIAGNOSTIC</th><th>CONDUITE</th></tr>
<tr class="odd">
  <td>2020-01-02 09:30:00</td><td>CONSULTA DE RETINA</td>
  <td>DR A</td><td>RDP AO</td><td>TRATAMIENTO</td>
</tr>
</tbody></table>
"""

ARCHIVO_HTML = """
<ul>
<li class="timeline-yellow">
  <div class="timeline-time">
    <span class="time"> 2024-10-10</span><span class="date"> 12:00</span>
  </div>
  <div class="timeline-body">
    <h2 style="color:#069">CONSULTA DE RETINA<small> doctor x</small>
    <a href="#">visualizaci\u00f3n</a></h2>
    <div class="timeline-content">
      <label> Diagn\u00f3stico: Glaucoma Cronico Simple </label>
      <label> Conduite: TRATAMIENTO MEDICO </label>
    </div>
  </div>
</li>
</ul>
"""


def test_parse_info_txt_dr_format():
    info = parse_info_txt("1963-12-06 , |BATNA BATNA, homme")
    assert info["sex"] == "M"
    assert info["birth_date"] == "1963-12-06"
    assert info["birth_year"] == 1963
    assert info["region_raw"] == "BATNA BATNA"


def test_parse_info_txt_glaucoma_format():
    info = parse_info_txt(
        "TEST NAME | 56 ans | OUARGLA | 0000 | QUITTANCE : 1 | 1969-12-29 | Femme"
    )
    assert info["sex"] == "F"
    assert info["birth_date"] == "1969-12-29"
    assert info["region_raw"] == "OUARGLA"


def test_parse_date_rejects_identifier_tokens():
    assert parse_date("0662-08-18-01 |1972-02-20") == "1972-02-20"
    assert parse_date("0660-74-04-15") == ""


def test_parse_consultas_html():
    rows = parse_consultas_html(CONSULTAS_HTML)
    assert len(rows) == 1
    assert rows[0]["date"] == "2020-01-02"
    assert rows[0]["time"] == "09:30:00"
    assert rows[0]["event_type"] == "CONSULTA DE RETINA"
    assert rows[0]["diagnosis_raw"] == "RDP AO"


def test_parse_archivo_html():
    rows = parse_archivo_html(ARCHIVO_HTML)
    assert len(rows) == 1
    assert rows[0]["date"] == "2024-10-10"
    assert rows[0]["time"] == "12:00"
    assert rows[0]["event_type"] == "CONSULTA DE RETINA"
    assert rows[0]["doctor"] == "doctor x"
    assert rows[0]["diagnosis_raw"] == "Glaucoma Cronico Simple"
    assert rows[0]["conduct"] == "TRATAMIENTO MEDICO"


def test_run_clinical_end_to_end(tmp_path):
    patient = tmp_path / "raw" / "2026.01" / "DR" / "1"
    patient.mkdir(parents=True)
    (patient / "info.txt").write_text("1970-01-01 , |OUARGLA, homme")
    (patient / "archivo del paciente.html").write_text(ARCHIVO_HTML)

    manifest = tmp_path / "manifest.jsonl"
    records = [
        {
            "path": "2026.01/DR/1/info.txt",
            "collection": "2026.01",
            "service": "DR",
            "patient_folder": "1",
        },
        {
            "path": "2026.01/DR/1/archivo del paciente.html",
            "collection": "2026.01",
            "service": "DR",
            "patient_folder": "1",
        },
        {
            "path": "Consents/consent.pdf",
            "collection": "Consents",
            "service": "",
            "patient_folder": "",
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    output_dir = tmp_path / "clinical"
    summary = run_clinical(tmp_path / "raw", manifest, output_dir)

    assert summary["patients"] == 1
    assert summary["visits"] == 1
    assert summary["diagnoses"] == 1

    with (output_dir / "patients.csv").open() as handle:
        patients = list(csv.DictReader(handle))
    assert patients[0]["sex"] == "M"
    assert patients[0]["service"] == "DR"

    with (output_dir / "visits.csv").open() as handle:
        visits = list(csv.DictReader(handle))
    assert visits[0]["diagnosis_norm"] == "glaucoma"

    with (output_dir / "diagnoses.csv").open() as handle:
        diagnoses = list(csv.DictReader(handle))
    assert diagnoses[0]["label"] == "glaucoma"


def test_run_clinical_merges_patient_alias(tmp_path):
    raw = tmp_path / "raw"
    old = raw / "2026.12.10" / "DR" / "1"
    new = raw / "2026.12.16" / "DR" / "1"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "info.txt").write_text("1970-01-01 , |OUARGLA, homme")
    (new / "info.txt").write_text("1970-01-01 , |OUARGLA, homme")
    (old / "Consultas.html").write_text(
        CONSULTAS_HTML.replace("2020-01-02", "2020-01-02")
    )
    (new / "Consultas.html").write_text(
        CONSULTAS_HTML.replace("2020-01-02", "2021-03-04")
    )

    manifest = tmp_path / "manifest.jsonl"
    records = [
        {
            "path": "2026.12.10/DR/1/info.txt",
            "collection": "2026.12.10",
            "service": "DR",
            "patient_folder": "1",
        },
        {
            "path": "2026.12.10/DR/1/Consultas.html",
            "collection": "2026.12.10",
            "service": "DR",
            "patient_folder": "1",
        },
        {
            "path": "2026.12.16/DR/1/info.txt",
            "collection": "2026.12.16",
            "service": "DR",
            "patient_folder": "1",
        },
        {
            "path": "2026.12.16/DR/1/Consultas.html",
            "collection": "2026.12.16",
            "service": "DR",
            "patient_folder": "1",
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    aliases = tmp_path / "aliases.csv"
    aliases.write_text(
        "source_patient_id,canonical_patient_id\n"
        "2026.12.16:DR:1,2026.12.10:DR:1\n"
    )
    output_dir = tmp_path / "clinical"
    summary = run_clinical(
        raw, manifest, output_dir, patient_aliases=aliases
    )

    assert summary["patients"] == 1
    assert summary["visits"] == 2
    with (output_dir / "patients.csv").open() as handle:
        patients = list(csv.DictReader(handle))
    assert patients[0]["patient_id"] == "2026.12.10:DR:1"
    assert patients[0]["collection"] == "2026.12.10"
    with (output_dir / "visits.csv").open() as handle:
        visits = list(csv.DictReader(handle))
    assert {visit["patient_id"] for visit in visits} == {"2026.12.10:DR:1"}
