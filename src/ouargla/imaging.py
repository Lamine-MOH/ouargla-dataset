"""Extract Optovue report metadata and crop report regions."""

from __future__ import annotations

import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ouargla.ocr import OCRBackend, get_backend

SCAN_FIELDS = [
    "image_id",
    "report_id",
    "patient_id",
    "collection",
    "service",
    "patient_folder",
    "source_file",
    "eye",
    "layout",
    "setting",
    "scan_date",
    "scan_time",
    "serial_number",
    "ssi",
    "focus",
    "axial",
    "n_crops",
    "crop_dir",
    "ocr_engine",
    "status",
]

_BACKENDS: dict[str, OCRBackend] = {}


def _cached_backend(name: str) -> OCRBackend:
    if name not in _BACKENDS:
        _BACKENDS[name] = get_backend(name)
    return _BACKENDS[name]


def load_templates(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_setting(text: str) -> str:
    low = text.lower()
    if "radial" in low:
        return "macula-radial-12"
    if "line" in low:
        return "macula-line"
    if "map" in low:
        return "macula-map-X-Y"
    return ""


def _parse_datetimes(tokens: list[str]) -> list[tuple[str, str]]:
    merged = []
    for token in tokens:
        match = re.search(
            r"(\d{2})/(\d{2})/(\d{4})\s*(\d{2}):(\d{2}):(\d{2})", token
        )
        if match:
            day, month, year, hour, minute, second = match.groups()
            merged.append(
                (f"{year}-{month}-{day}", f"{hour}:{minute}:{second}")
            )
    if merged:
        return merged

    dates = []
    for token in tokens:
        match = re.search(r"\b(\d{2})/(\d{2})/(\d{4})\b", token)
        if match:
            day, month, year = match.groups()
            dates.append(f"{year}-{month}-{day}")
    times = []
    for token in tokens:
        match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})", token.strip())
        if match:
            times.append(":".join(match.groups()))
    return list(zip(dates, times, strict=False))


def _pair(values: list, count: int) -> list:
    if not values:
        return [""] * count
    if len(values) == 1 and count > 1:
        return values * count
    return (values + [""] * count)[:count]


def parse_header(tokens: list[str]) -> dict:
    """Parse header OCR tokens into a setting, eye and per-eye rows."""
    setting = ""
    eye = "unknown"
    for token in tokens:
        if "oct setting" in token.lower() and not setting:
            setting = canonical_setting(token)
        match = re.search(r"Eye\s*:\s*(Both|L|R)\b", token, flags=re.I)
        if match:
            eye = {"both": "both", "l": "left", "r": "right"}[
                match.group(1).lower()
            ]

    if eye == "both":
        row_eyes = ["OD", "OS"]
        layout = "both"
    elif eye == "right":
        row_eyes = ["OD"]
        layout = "single"
    elif eye == "left":
        row_eyes = ["OS"]
        layout = "single"
    else:
        row_eyes = ["U"]
        layout = "unknown"

    serials = [t.strip() for t in tokens if re.fullmatch(r"\d{5,8}", t.strip())]
    versions = [
        t.strip() for t in tokens if re.fullmatch(r"\d{5}/\d+\.\d+\.\d+", t.strip())
    ]
    datetimes = _parse_datetimes(tokens)
    ssi = [
        int(t.strip().split("/")[0])
        for t in tokens
        if re.fullmatch(r"\d{1,2}/10", t.strip())
    ]
    focus = []
    for token in tokens:
        match = re.fullmatch(r"([+-]?\d+,\d{1,2})", token.strip())
        if match:
            focus.append(float(match.group(1).replace(",", ".")))
    axial = ["Gullstrand" for t in tokens if "gullstrand" in t.lower()]

    count = len(row_eyes)
    rows = {}
    aligned = {
        "serial_number": _pair(serials, count),
        "version": _pair(versions, count),
        "datetime": _pair(datetimes, count),
        "ssi": _pair(ssi, count),
        "focus": _pair(focus, count),
        "axial": _pair(axial, count),
    }
    for index, eye_code in enumerate(row_eyes):
        date, time = aligned["datetime"][index] or ("", "")
        rows[eye_code] = {
            "serial_number": aligned["serial_number"][index],
            "version": aligned["version"][index],
            "scan_date": date,
            "scan_time": time,
            "ssi": aligned["ssi"][index],
            "focus": aligned["focus"][index],
            "axial": aligned["axial"][index],
        }

    return {"setting": setting, "eye": eye, "layout": layout, "rows": rows}


def _crop(image: np.ndarray, rect: list[float], path: Path) -> Path | None:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = rect
    left = max(0, min(width, int(round(x0 * width))))
    right = max(0, min(width, int(round(x1 * width))))
    top = max(0, min(height, int(round(y0 * height))))
    bottom = max(0, min(height, int(round(y1 * height))))
    if right <= left or bottom <= top:
        return None
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop)
    return path


def crop_regions(
    image: np.ndarray,
    setting: str,
    layout: str,
    eye: str,
    templates: dict,
    output_dir: Path,
) -> list[Path]:
    """Crop the template regions for one eye."""
    setting_templates = templates.get("settings", {}).get(setting)
    if not setting_templates:
        return []

    if layout == "both":
        region_map = dict(setting_templates.get("both", {}).get("shared", {}))
        region_map.update(setting_templates.get("both", {}).get(eye, {}))
    else:
        region_map = dict(setting_templates.get("single", {}).get(eye, {}))

    paths = []
    for name, rect in region_map.items():
        safe_name = name.replace("/", "-").replace(" ", "_")
        path = _crop(image, rect, output_dir / f"{safe_name}.png")
        if path is not None:
            paths.append(path)
    return paths


def process_report(
    report: dict,
    raw_root: Path,
    templates: dict,
    ocr_name: str,
    output_dir: Path,
) -> list[dict]:
    """Process one Optovue report and return one record per eye."""
    report_id = report["sha256"][:16]
    patient_id = (
        f"{report['collection']}:{report['service']}:{report['patient_folder']}"
    )
    base = {
        "report_id": report_id,
        "patient_id": patient_id,
        "collection": report["collection"],
        "service": report["service"],
        "patient_folder": report["patient_folder"],
        "source_file": report["path"],
        "ocr_engine": ocr_name,
    }

    source = raw_root / report["path"]
    image = cv2.imread(str(source))
    if image is None:
        return [
            {
                **base,
                "image_id": f"{report_id}-U",
                "eye": "U",
                "layout": "unknown",
                "setting": "",
                "scan_date": "",
                "scan_time": "",
                "serial_number": "",
                "ssi": "",
                "focus": "",
                "axial": "",
                "n_crops": 0,
                "crop_dir": "",
                "status": "read_error",
            }
        ]

    height = image.shape[0]
    band = image[0 : int(height * 0.14), :]
    band = cv2.resize(band, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    texts = [text for text, _score in _cached_backend(ocr_name).read(band)]
    header = parse_header(texts)

    records = []
    for eye, details in header["rows"].items():
        image_id = f"{report_id}-{eye}"
        crop_dir = output_dir / "crops" / image_id
        paths = crop_regions(
            image,
            header["setting"],
            header["layout"],
            eye,
            templates,
            crop_dir,
        )
        if not texts:
            status = "no_ocr"
        elif not header["setting"]:
            status = "no_setting"
        elif not paths:
            status = "no_template"
        else:
            status = "ok"
        records.append(
            {
                **base,
                "image_id": image_id,
                "eye": eye,
                "layout": header["layout"],
                "setting": header["setting"],
                "scan_date": details["scan_date"],
                "scan_time": details["scan_time"],
                "serial_number": details["serial_number"],
                "ssi": details["ssi"],
                "focus": details["focus"],
                "axial": details["axial"],
                "n_crops": len(paths),
                "crop_dir": str(crop_dir) if paths else "",
                "status": status,
            }
        )
    return records


def _worker(task: tuple) -> list[dict]:
    report, raw_root, templates, ocr_name, output_dir = task
    return process_report(
        report, Path(raw_root), templates, ocr_name, Path(output_dir)
    )


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def select_reports(records: list[dict], device: str) -> list[dict]:
    """Select unique Optovue reports for the given device."""
    return [
        record
        for record in records
        if record.get("modality") == "optovue_oct"
        and record.get("device", device) == device
        and not record.get("duplicate_of")
    ]


def run_imaging(
    raw_root: Path,
    manifest_path: Path,
    output_dir: Path,
    templates_path: Path,
    device: str = "optovue",
    ocr_name: str = "auto",
    limit: int | None = None,
    workers: int = 1,
) -> dict:
    """Extract metadata and crops for all Optovue reports in the manifest."""
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not templates_path.is_file():
        raise FileNotFoundError(f"templates not found: {templates_path}")

    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reports = select_reports(records, device)
    reports.sort(key=lambda record: record["path"])
    if limit is not None:
        reports = reports[:limit]

    templates = load_templates(templates_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (report, str(raw_root), templates, ocr_name, str(output_dir))
        for report in reports
    ]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            grouped = list(pool.map(_worker, tasks))
    else:
        grouped = [_worker(task) for task in tasks]

    scans = [record for group in grouped for record in group]
    scans.sort(key=lambda record: (record["source_file"], record["eye"]))

    _write_csv(output_dir / "scans.csv", SCAN_FIELDS, scans)

    statuses: dict[str, int] = {}
    for record in scans:
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
    summary = {
        "reports": len(reports),
        "scans": len(scans),
        "crops": sum(int(record["n_crops"]) for record in scans),
        "statuses": statuses,
        "output_dir": str(output_dir),
        "ocr_engine": ocr_name,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
