import csv

from ouargla.linking import link_scans


def _write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_link_scans(tmp_path):
    scans_path = tmp_path / "scans.csv"
    _write(
        scans_path,
        ["image_id", "patient_id", "eye", "scan_date"],
        [
            {
                "image_id": "s1",
                "patient_id": "p1",
                "eye": "OD",
                "scan_date": "2024-10-10",
            },
            {
                "image_id": "s2",
                "patient_id": "p1",
                "eye": "OS",
                "scan_date": "2024-12-01",
            },
            {"image_id": "s3", "patient_id": "p2", "eye": "OD", "scan_date": ""},
            {
                "image_id": "s4",
                "patient_id": "p2",
                "eye": "OS",
                "scan_date": "2024-01-02",
            },
        ],
    )

    visits_path = tmp_path / "visits.csv"
    _write(
        visits_path,
        ["visit_id", "patient_id", "date", "diagnosis_norm"],
        [
            {
                "visit_id": "v0",
                "patient_id": "p1",
                "date": "2024-10-10",
                "diagnosis_norm": "",
            },
            {
                "visit_id": "v2",
                "patient_id": "p1",
                "date": "2024-10-08",
                "diagnosis_norm": "glaucoma",
            },
            {
                "visit_id": "v3",
                "patient_id": "p2",
                "date": "2024-01-01",
                "diagnosis_norm": "",
            },
        ],
    )

    output_dir = tmp_path / "links"
    summary = link_scans(scans_path, visits_path, output_dir, window_days=7)

    assert summary["scans"] == 4
    assert summary["linked"] == 2
    assert summary["unlinked"] == 2
    assert summary["labelled"] == 1
    assert summary["unlabelled_linked"] == 1

    links = {link["image_id"]: link for link in _read(output_dir / "links.csv")}
    assert links["s1"]["visit_id"] == "v2"
    assert links["s1"]["visit_date"] == "2024-10-08"
    assert links["s1"]["delta_days"] == "2"
    assert links["s1"]["diagnosis_norm"] == "glaucoma"
    assert links["s1"]["linked"] == "True"
    assert links["s1"]["has_label"] == "True"
    assert links["s1"]["link_status"] == "linked_labelled"
    assert links["s2"]["linked"] == "False"
    assert links["s3"]["linked"] == "False"
    assert links["s4"]["visit_id"] == "v3"
    assert links["s4"]["delta_days"] == "1"
    assert links["s4"]["linked"] == "True"
    assert links["s4"]["has_label"] == "False"
    assert links["s4"]["link_status"] == "linked_unlabelled"


def test_link_scans_require_label(tmp_path):
    scans_path = tmp_path / "scans.csv"
    _write(
        scans_path,
        ["image_id", "patient_id", "eye", "scan_date"],
        [
            {
                "image_id": "s1",
                "patient_id": "p1",
                "eye": "OD",
                "scan_date": "2024-10-10",
            },
            {
                "image_id": "s2",
                "patient_id": "p1",
                "eye": "OS",
                "scan_date": "2024-10-11",
            },
        ],
    )
    visits_path = tmp_path / "visits.csv"
    _write(
        visits_path,
        ["visit_id", "patient_id", "date", "diagnosis_norm"],
        [
            {
                "visit_id": "v1",
                "patient_id": "p1",
                "date": "2024-10-10",
                "diagnosis_norm": "",
            },
            {
                "visit_id": "v2",
                "patient_id": "p1",
                "date": "2024-10-20",
                "diagnosis_norm": "glaucoma",
            },
        ],
    )

    summary = link_scans(
        scans_path,
        visits_path,
        tmp_path / "links",
        window_days=7,
        require_label=True,
    )
    assert summary["linked"] == 0
    assert summary["labelled"] == 0
    assert summary["unlinked"] == 2
