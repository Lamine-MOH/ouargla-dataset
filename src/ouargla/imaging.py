"""Extract Optovue report metadata and crop report regions."""

from __future__ import annotations

import csv
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ouargla.aliases import canonical_patient_id, load_patient_aliases
from ouargla.ocr import OCRBackend, get_backend, resolve_backend_name

logger = logging.getLogger(__name__)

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

_BACKENDS: dict[tuple[str, bool], OCRBackend] = {}


def _cached_backend(name: str, gpu: bool = False) -> OCRBackend:
    key = (name, gpu)
    if key not in _BACKENDS:
        _BACKENDS[key] = get_backend(name, gpu=gpu)
    return _BACKENDS[key]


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
    ocr_gpu: bool = False,
    patient_aliases: dict[str, str] | None = None,
) -> list[dict]:
    """Process one Optovue report and return one record per eye."""
    report_id = report["sha256"][:16]
    source_patient_id = (
        f"{report['collection']}:{report['service']}:{report['patient_folder']}"
    )
    patient_id = canonical_patient_id(
        source_patient_id, patient_aliases or {}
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
    texts = [
        text for text, _score in _cached_backend(ocr_name, ocr_gpu).read(band)
    ]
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
                "crop_dir": (Path("crops") / image_id).as_posix() if paths else "",
                "status": status,
            }
        )
    return records


def _worker(task: tuple) -> list[dict]:
    (
        report,
        raw_root,
        templates,
        ocr_name,
        output_dir,
        ocr_gpu,
        patient_aliases,
    ) = task
    return process_report(
        report,
        Path(raw_root),
        templates,
        ocr_name,
        Path(output_dir),
        ocr_gpu=ocr_gpu,
        patient_aliases=patient_aliases,
    )


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _load_completed(path: Path, ocr_name: str) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    completed: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("ocr_engine") == ocr_name and record.get("report_id"):
            completed.setdefault(record["report_id"], []).append(
                record.get("status", "")
            )
    return completed


def _normalize_crop_dir(value: str) -> str:
    if not value:
        return ""
    path = Path(value)
    if path.is_absolute():
        return (Path("crops") / path.name).as_posix()
    return path.as_posix()


def _append_journal(handle, records: list[dict]) -> None:
    for record in records:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _finalize_scans(path: Path) -> list[dict]:
    by_image: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record["crop_dir"] = _normalize_crop_dir(record.get("crop_dir", ""))
            by_image[record["image_id"]] = record
    scans = list(by_image.values())
    scans.sort(
        key=lambda record: (
            record.get("source_file", ""),
            record.get("eye", ""),
        )
    )
    return scans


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
    ocr_gpu: bool = False,
    limit: int | None = None,
    offset: int = 0,
    workers: int = 1,
    resume: bool = False,
    redo_no_template: bool = False,
    progress: bool = True,
    patient_aliases: Path | None = None,
) -> dict:
    """Extract metadata and crops for all Optovue reports in the manifest."""
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not templates_path.is_file():
        raise FileNotFoundError(f"templates not found: {templates_path}")

    aliases = load_patient_aliases(patient_aliases)
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resolved_ocr = resolve_backend_name(ocr_name, gpu=ocr_gpu)
    effective_gpu = ocr_gpu and resolved_ocr == "easyocr"
    reports = select_reports(records, device)
    reports.sort(key=lambda record: record["path"])
    if offset:
        reports = reports[offset:]
    if limit is not None:
        reports = reports[:limit]

    templates = load_templates(templates_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    journal_path = output_dir / "scans.jsonl"

    completed = _load_completed(journal_path, resolved_ocr) if resume else {}
    pending = []
    for report in reports:
        report_id = report["sha256"][:16]
        statuses = completed.get(report_id, [])
        skip = report_id in completed
        if (
            skip
            and redo_no_template
            and statuses
            and all(status == "no_template" for status in statuses)
        ):
            skip = False
        if not skip:
            pending.append(report)
    skipped = len(reports) - len(pending)
    logger.info(
        "imaging start: total=%d pending=%d skipped=%d workers=%d ocr=%s gpu=%s",
        len(reports),
        len(pending),
        skipped,
        workers,
        resolved_ocr,
        effective_gpu,
    )

    failed = 0
    processed = 0
    run_scans = 0
    run_crops = 0
    mode = "a" if resume else "w"

    with journal_path.open(mode, encoding="utf-8") as handle:
        bar = tqdm(
            total=len(pending),
            desc="imaging",
            unit="report",
            disable=not progress,
        )
        if workers > 1 and len(pending) > 1:
            tasks = [
                (
                    report,
                    str(raw_root),
                    templates,
                    resolved_ocr,
                    str(output_dir),
                    effective_gpu,
                    aliases,
                )
                for report in pending
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_worker, task): task[0] for task in tasks
                }
                for future in as_completed(futures):
                    report = futures[future]
                    try:
                        group = future.result()
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        logger.error(
                            "imaging failed: report=%s error=%s",
                            report.get("sha256", "")[:16],
                            exc,
                        )
                        bar.update(1)
                        continue
                    _append_journal(handle, group)
                    processed += 1
                    run_scans += len(group)
                    run_crops += sum(int(row["n_crops"]) for row in group)
                    bar.update(1)
                    bar.set_postfix(
                        scans=run_scans, crops=run_crops, failed=failed
                    )
                    if processed % 100 == 0:
                        logger.info(
                            "imaging progress: %d/%d reports, %d scans, "
                            "%d crops, %d failed",
                            processed,
                            len(pending),
                            run_scans,
                            run_crops,
                            failed,
                        )
        else:
            for report in pending:
                task = (
                    report,
                    str(raw_root),
                    templates,
                    resolved_ocr,
                    str(output_dir),
                    effective_gpu,
                    aliases,
                )
                try:
                    group = _worker(task)
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    logger.error(
                        "imaging failed: report=%s error=%s",
                        report.get("sha256", "")[:16],
                        exc,
                    )
                    bar.update(1)
                    continue
                _append_journal(handle, group)
                processed += 1
                run_scans += len(group)
                run_crops += sum(int(row["n_crops"]) for row in group)
                bar.update(1)
                bar.set_postfix(scans=run_scans, crops=run_crops, failed=failed)
                if processed % 100 == 0:
                    logger.info(
                        "imaging progress: %d/%d reports, %d scans, "
                        "%d crops, %d failed",
                        processed,
                        len(pending),
                        run_scans,
                        run_crops,
                        failed,
                    )
        bar.close()

    scans = _finalize_scans(journal_path)
    _write_csv(output_dir / "scans.csv", SCAN_FIELDS, scans)

    statuses: dict[str, int] = {}
    for record in scans:
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
    summary = {
        "reports": len(reports),
        "reports_completed": processed,
        "reports_skipped": skipped,
        "failed": failed,
        "scans": len(scans),
        "crops": sum(int(record["n_crops"]) for record in scans),
        "statuses": statuses,
        "output_dir": str(output_dir),
        "ocr_engine": resolved_ocr,
        "ocr_gpu": effective_gpu,
        "ocr_gpu_requested": ocr_gpu,
        "resumed": resume,
        "redo_no_template": redo_no_template,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "imaging done: completed=%d skipped=%d failed=%d scans=%d crops=%d",
        summary["reports_completed"],
        summary["reports_skipped"],
        summary["failed"],
        summary["scans"],
        summary["crops"],
    )
    return summary
