"""Extract clinical tables from hospital records."""

from __future__ import annotations

import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

from ouargla.aliases import canonical_patient_id, load_patient_aliases
from ouargla.ontology import map_diagnosis, normalize_text

PATIENT_FIELDS = [
    "patient_id",
    "collection",
    "service",
    "patient_folder",
    "sex",
    "birth_date",
    "birth_year",
    "region_raw",
]
VISIT_FIELDS = [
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
]
DIAGNOSIS_FIELDS = [
    "visit_id",
    "patient_id",
    "date",
    "diagnosis_raw",
    "label",
    "source",
]


def _clean(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def parse_date(value: str) -> str:
    """Return a plausible ISO date from common formats, or an empty string."""
    if not value:
        return ""

    def _valid(year: int, month: int, day: int) -> bool:
        return 1850 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31

    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", value):
        year, month, day = (int(part) for part in match.groups())
        if _valid(year, month, day):
            return f"{year:04d}-{month:02d}-{day:02d}"

    for match in re.finditer(r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b", value):
        day, month, year = (int(part) for part in match.groups())
        if _valid(year, month, day):
            return f"{year:04d}-{month:02d}-{day:02d}"

    return ""


def split_datetime(value: str) -> tuple[str, str]:
    date = parse_date(value)
    match = re.search(r"\b(\d{2}:\d{2}(?::\d{2})?)\b", value)
    return date, match.group(1) if match else ""


def parse_info_txt(text: str) -> dict:
    """Parse demographics without keeping the patient name."""
    fields = [
        re.sub(r"\s+", " ", part).strip()
        for part in text.replace(",", " | ").split("|")
        if part.strip()
    ]

    birth_date = next((date for date in map(parse_date, fields) if date), "")
    birth_year = int(birth_date[:4]) if birth_date else ""

    low = normalize_text(text)
    if "femme" in low or "feminin" in low or "female" in low:
        sex = "F"
    elif "homme" in low or "masculin" in low or "male" in low:
        sex = "M"
    else:
        sex = "U"

    candidates: list[str] = []
    for field in fields:
        field_low = normalize_text(field)
        if re.search(r"\d", field):
            continue
        if re.search(r"\b(homme|femme|masculin|feminin|male|female)\b", field_low):
            continue
        if field_low in {"ans", "an", "years", "age"}:
            continue
        candidates.append(field)

    region = ""
    if len(candidates) >= 2:
        region = candidates[1]
    elif candidates:
        region = candidates[0]

    return {
        "sex": sex,
        "birth_date": birth_date,
        "birth_year": birth_year,
        "region_raw": region,
    }


def parse_consultas_html(text: str) -> list[dict]:
    """Parse the Consultas.html consultation table."""
    rows: list[dict] = []
    for table_row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, flags=re.S | re.I):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", table_row, flags=re.S | re.I)
        if len(cells) < 4:
            continue
        values = [_clean(cell) for cell in cells]
        date, time = split_datetime(values[0])
        if not date:
            continue
        rows.append(
            {
                "date": date,
                "time": time,
                "event_type": values[1],
                "doctor": values[2],
                "diagnosis_raw": values[3],
                "conduct": values[4] if len(values) > 4 else "",
                "source": "consultas",
            }
        )
    return rows


def parse_archivo_html(text: str) -> list[dict]:
    """Parse the archivo del paciente timeline."""
    rows: list[dict] = []
    items = re.findall(
        r'<li class="timeline-[^"]*">(.*?)</li>', text, flags=re.S | re.I
    )
    for item in items:
        date_match = re.search(r'class="time">\s*([^<]+)', item)
        date = parse_date(date_match.group(1)) if date_match else ""
        if not date:
            continue
        time_match = re.search(r'class="date">\s*([^<]+)', item)
        time = time_match.group(1).strip() if time_match else ""

        heading = re.search(r"<h2[^>]*>(.*?)</h2>", item, flags=re.S | re.I)
        heading_html = heading.group(1) if heading else ""
        small = re.search(r"<small[^>]*>(.*?)</small>", heading_html, flags=re.S | re.I)
        doctor = _clean(small.group(1)) if small else ""
        heading_no_links = re.sub(
            r"<a\b[^>]*>.*?</a>", " ", heading_html, flags=re.S | re.I
        )
        event_html = heading_no_links.split("<small", 1)[0]
        event_type = _clean(event_html)

        diagnosis = re.search(
            r"Diagn[oó]stico:\s*(.*?)</label>", item, flags=re.S | re.I
        )
        conduct = re.search(r"Conduite:\s*(.*?)</label>", item, flags=re.S | re.I)

        rows.append(
            {
                "date": date,
                "time": time,
                "event_type": event_type,
                "doctor": doctor,
                "diagnosis_raw": _clean(diagnosis.group(1)) if diagnosis else "",
                "conduct": _clean(conduct.group(1)) if conduct else "",
                "source": "archivo",
            }
        )
    return rows


def parse_consulta_details(text: str) -> dict:
    """Parse a detailed CONSULTA page for date, diagnosis and IOP."""
    cleaned = _clean(text)

    date = parse_date(cleaned)
    diagnosis = ""
    match = re.search(
        r"DIAGN[ÓO]STICO(.*?)(?:ANTECEDENTES|MOTIVO DE CONSULTA)",
        cleaned,
        flags=re.I | re.S,
    )
    if match:
        diagnosis = match.group(1).strip(" |")

    def _iop(pattern: str) -> int | str:
        found = re.search(pattern, cleaned, flags=re.I)
        if not found:
            return ""
        value = int(found.group(1))
        return value if 1 <= value <= 60 else ""

    return {
        "date": date,
        "diagnosis_raw": diagnosis,
        "iop_od": _iop(r"PIO\s*OD[^0-9]{0,60}(\d{1,2})"),
        "iop_os": _iop(r"(?:PIO\s*)?OI[^0-9]{0,60}(\d{1,2})"),
    }


def _read_text(raw_root: Path, relative: str) -> str:
    return (raw_root / relative).read_text(encoding="utf-8", errors="ignore")


def _classify_file(name: str) -> str:
    lower = name.lower()
    if lower == "info.txt":
        return "info"
    if lower.endswith(".html") and lower.startswith("consultas"):
        return "consultas"
    if lower.endswith(".html") and "archivo" in lower:
        return "archivo"
    if (
        lower.endswith(".html")
        and name.upper().startswith("CONSULTA")
        and not lower.startswith("consultas")
    ):
        return "consulta"
    return "ignore"


def _group_records(
    records: list[dict], aliases: dict[str, str] | None = None
) -> dict[str, dict]:
    aliases = aliases or {}
    groups: dict[str, dict] = {}
    for record in records:
        service = record.get("service", "")
        patient_folder = record.get("patient_folder", "")
        if not service or not patient_folder:
            continue
        source_id = f"{record['collection']}:{service}:{patient_folder}"
        patient_id = canonical_patient_id(source_id, aliases)
        if patient_id == source_id:
            collection, canonical_service, canonical_folder = (
                record["collection"],
                service,
                patient_folder,
            )
        else:
            parts = patient_id.split(":", 2)
            if len(parts) != 3 or not all(parts):
                raise ValueError(f"invalid canonical patient ID: {patient_id}")
            collection, canonical_service, canonical_folder = parts
        group = groups.setdefault(
            patient_id,
            {
                "collection": collection,
                "service": canonical_service,
                "patient_folder": canonical_folder,
                "files": [],
            },
        )
        group["files"].append(record["path"])
    return groups


def _dedupe(rows: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    unique: list[dict] = []
    for row in rows:
        key = (
            row["date"],
            row["time"],
            row["event_type"],
            row["diagnosis_raw"],
            row["conduct"],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def run_clinical(
    raw_root: Path,
    manifest_path: Path,
    output_dir: Path,
    patient_aliases: Path | None = None,
) -> dict:
    """Build patient, visit and diagnosis tables from the manifest."""
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    aliases = load_patient_aliases(patient_aliases)
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    groups = _group_records(records, aliases)

    patients: list[dict] = []
    visits: list[dict] = []
    diagnoses: list[dict] = []
    unmapped: Counter[str] = Counter()

    for patient_id, group in sorted(groups.items()):
        files = group["files"]
        by_kind: dict[str, list[str]] = {
            "info": [],
            "consultas": [],
            "archivo": [],
            "consulta": [],
        }
        for relative in files:
            kind = _classify_file(Path(relative).name)
            if kind in by_kind:
                by_kind[kind].append(relative)

        info_text = _read_text(raw_root, by_kind["info"][0]) if by_kind["info"] else ""
        demographics = (
            parse_info_txt(info_text)
            if info_text
            else {"sex": "U", "birth_date": "", "birth_year": "", "region_raw": ""}
        )

        rows: list[dict] = []
        for relative in by_kind["consultas"]:
            rows.extend(parse_consultas_html(_read_text(raw_root, relative)))
        if not rows:
            for relative in by_kind["archivo"]:
                rows.extend(parse_archivo_html(_read_text(raw_root, relative)))

        details = [
            parse_consulta_details(_read_text(raw_root, relative))
            for relative in by_kind["consulta"]
        ]
        iop_by_date = {item["date"]: item for item in details if item["date"]}

        if not rows:
            for item in details:
                if item["date"]:
                    rows.append(
                        {
                            "date": item["date"],
                            "time": "",
                            "event_type": "CONSULTA",
                            "doctor": "",
                            "diagnosis_raw": item["diagnosis_raw"],
                            "conduct": "",
                            "source": "consulta",
                        }
                    )

        rows = _dedupe(rows)
        rows.sort(key=lambda row: (row["date"], row["time"], row["event_type"]))

        patients.append(
            {
                "patient_id": patient_id,
                "collection": group["collection"],
                "service": group["service"],
                "patient_folder": group["patient_folder"],
                **demographics,
            }
        )

        for index, row in enumerate(rows):
            labels = map_diagnosis(row["diagnosis_raw"])
            if row["diagnosis_raw"] and not labels:
                unmapped[row["diagnosis_raw"]] += 1

            visit_id = f"{patient_id}|{row['date']}|{row['event_type']}|{index:04d}"
            iop = iop_by_date.get(row["date"], {})
            visits.append(
                {
                    "visit_id": visit_id,
                    "patient_id": patient_id,
                    "date": row["date"],
                    "time": row["time"],
                    "event_type": row["event_type"],
                    "doctor": row["doctor"],
                    "diagnosis_raw": row["diagnosis_raw"],
                    "diagnosis_norm": ";".join(labels),
                    "conduct": row["conduct"],
                    "iop_od": iop.get("iop_od", ""),
                    "iop_os": iop.get("iop_os", ""),
                    "source": row["source"],
                }
            )
            for label in labels:
                diagnoses.append(
                    {
                        "visit_id": visit_id,
                        "patient_id": patient_id,
                        "date": row["date"],
                        "diagnosis_raw": row["diagnosis_raw"],
                        "label": label,
                        "source": row["source"],
                    }
                )

    _write_csv(output_dir / "patients.csv", PATIENT_FIELDS, patients)
    _write_csv(output_dir / "visits.csv", VISIT_FIELDS, visits)
    _write_csv(output_dir / "diagnoses.csv", DIAGNOSIS_FIELDS, diagnoses)
    _write_csv(
        output_dir / "unmapped_diagnoses.csv",
        ["diagnosis_raw", "count"],
        [
            {"diagnosis_raw": raw, "count": count}
            for raw, count in unmapped.most_common()
        ],
    )

    summary = {
        "patients": len(patients),
        "visits": len(visits),
        "diagnoses": len(diagnoses),
        "unmapped_unique": len(unmapped),
        "output_dir": str(output_dir),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
