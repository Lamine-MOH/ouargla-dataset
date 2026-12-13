# Extraction Pipeline

The pipeline is a Python package in `src/ouargla/`. It converts the hospital
exports into the released tables.

## Modules

### `inventory`

- Walk the raw collection and record every file in `manifest.jsonl`.
- Classify modality by resolution and header OCR.
- Flag consent files with `modality = consent`.
- Compute SHA-256 and detect duplicates.
- Record collection and snapshot tags.

### `clinical`

- Parse `info.txt` for demographics.
- Parse `Consultas.html` tables: date, type, doctor, diagnosis, conduct.
- Parse `CONSULTA*.html` for intra-ocular pressure and diagnosis.
- Parse `archivo del paciente.html` for older collections.
- Normalise diagnoses with the rules in `src/ouargla/ontology.py`.
- Emit the patients, visits, and diagnoses tables.

### `imaging`

For Optovue reports:

1. Read the report and crop the header band.
2. Upscale the header band and run OCR (RapidOCR by default; EasyOCR optional).
3. Parse the OCT setting, laterality (`Both`, `L`, `R`), serial number, date,
   time, SSI, focus, and axial length.
4. Select the layout template (`both` or `single`) from the parsed laterality.
5. Crop the regions (SLO, thickness map, thickness graph, HD B-scan, small
   B-scans, comparison thickness) using coordinates stored as fractions of the
   report size.
6. Write one row per eye to `scans.csv` and save crops per image.
- Journal each completed report to `scans.jsonl`. `--resume` skips completed
  reports; failed reports are not journaled and are retried.
- `--offset` and `--limit` select a slice of the report list.
- `--progress` shows a progress bar; use `--no-progress` for log files.
- `--ocr-gpu` uses EasyOCR on CUDA. RapidOCR is CPU-only and ignores the flag.

Topcon and perimetry templates are added for v2.

### `link`

- Join each scan to its patient.
- Prefer the nearest labelled visit within a window (default 7 days); fall back
  to the nearest visit if none is labelled.
- Attach the visit labels to the scan.
- Flag unlinked scans.
- Scans with no labelled visit nearby keep empty labels; widen
  `--window-days` when needed.

### `deid`

- Read the clinical, imaging, and link tables.
- Replace patient identifiers with salted SHA-256 hashes. The salt is read from
  `OUARGLA_DEID_SALT` and is never stored in the repository.
- Drop direct identifiers (patient folder, doctor, region, full birth date).
- Redact phone-like and long digit sequences from free text.
- Rewrite image paths to `images/<image_id>` and optionally copy crops.
- Write `patients.csv`, `visits.csv`, `diagnoses.csv`, `scans.csv`, and
  `links.csv` to the release directory.
- The default tier is `internal`. Use `--tier public` only after consent review.

Image redaction for scanned records is a v2 task.

### `assemble`

- Validate the de-identified tables with Pydantic models.
- Build patient-level stratified splits.
- Write the datasheet, Croissant metadata, release metadata, and checksums.
- Optionally export Parquet.

### `qc`

- Check required tables, unique IDs, foreign keys, and split coverage.
- Check that crop directories exist.
- Report missing values and label/link coverage.
- Optionally verify checksums.

## CLI

```bash
uv run ouargla inventory  --raw raw --snapshot YYYY-MM-DD
uv run ouargla clinical   --raw raw --manifest manifest/latest.jsonl --output-dir clinical
uv run ouargla imaging    --raw raw --manifest manifest/latest.jsonl --output-dir imaging --ocr rapidocr --workers 8 --resume
uv run ouargla link       --imaging imaging/scans.csv --clinical clinical/visits.csv --output-dir links
uv run ouargla deid       --clinical clinical --imaging imaging/scans.csv --links links/links.csv --output-dir deid --tier internal
uv run ouargla assemble   --deid deid --output-dir release --version v1.0 --snapshot YYYY-MM-DD
uv run ouargla qc         --release release --output-dir qc
```

## Dependencies

- OCR: RapidOCR (default, CPU) or EasyOCR (`--ocr easyocr`).
- GPU OCR: `--ocr easyocr --ocr-gpu` requires the `easyocr` extra and a
  CUDA-enabled PyTorch build.
- Image processing: OpenCV, NumPy, Pillow.
- Data: CSV and JSON outputs; pandas/Pydantic for later stages.
- Packaging: `pyproject.toml`, managed with `uv`. OCR is an optional extra
  (`uv sync --extra ocr`).
