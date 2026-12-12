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

1. Locate the report content area.
2. OCR the header band to read the OCT setting, laterality (`Both`, `L`, `R`),
   version, and serial number.
3. Normalise the image to a canonical frame. Coordinates are stored as
   fractions of the content area.
4. Select the layout template (`both` or `single`) and the regions: SLO,
   thickness map, thickness graph, HD B-scan, small B-scans, comparison
   thickness.
5. OCR each text field. Retry with a fallback preprocessor when confidence is
   low.
6. Parse numbers with range checks (SSI 0-10, axial 20-30 mm, thickness
   50-900 um).
7. Crop and store the regions.

Topcon and perimetry templates are added for v2.

### `link`

- Join each scan to its patient.
- Match the scan date to the nearest visit within a window (default 7 days).
- Attach the visit labels to the scan.
- Flag unlinked scans.

### `deid`

- Remove names, phone numbers, addresses, and record numbers from text.
- Redact identifier zones in images.
- Replace patient identifiers with salted hashes.

### `dataset`

- Validate tables with Pydantic models.
- Build patient-level stratified splits.
- Generate the datasheet, Croissant metadata, and checksums.
- Export CSV or Parquet, HuggingFace datasets, and COCO boxes for crops.

### `qc`

- Compute dataset statistics per collection and label.
- Detect duplicate and near-duplicate reports.
- Report missing-field and OCR failure rates.

## CLI

```bash
uv run ouargla inventory  --raw data/raw --snapshot YYYY-MM-DD
uv run ouargla clinical   --raw raw --manifest manifest/latest.jsonl --output-dir clinical
uv run ouargla imaging    --device optovue --workers 8
uv run ouargla link       --window-days 7
uv run ouargla deid       --tier public
uv run ouargla assemble   --version v1.0
uv run ouargla qc         --version v1.0
```

## Dependencies

- OCR: PaddleOCR or Tesseract, with EasyOCR as fallback. Results are cached.
- Image processing: OpenCV, NumPy, Pillow.
- Data: pandas or Polars, Pydantic, PyArrow.
- Packaging: `pyproject.toml`, managed with `uv`.
