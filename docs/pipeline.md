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
- `crop_dir` is relative to the imaging output directory: `crops/<image_id>`.
- Both-eye templates exist for `macula-radial-12`, `macula-line`, and
  `macula-map-X-Y`.
- Journal each completed report to `scans.jsonl`. `--resume` skips completed
  reports; failed reports are not journaled and are retried.
- `--redo-no-template` reprocesses reports whose scans are all `no_template`.
  Use it after adding or fixing a layout template.
- `--offset` and `--limit` select a slice of the report list.
- `--progress` shows a progress bar; use `--no-progress` for log files.
- `--ocr-gpu` uses EasyOCR on CUDA. RapidOCR is CPU-only and ignores the flag.

Topcon and perimetry templates are added for v2.

### `link`

- Join each scan to its patient.
- Prefer the nearest labelled visit within a window (default 7 days); fall back
  to the nearest visit if none is labelled.
- Attach the visit labels to the scan.
- Write `linked`, `has_label`, and `link_status`. A scan can be linked to an
  unlabelled visit.
- `--require-label` restricts matching to labelled visits and reports pure label
  coverage.
- The release uses a 30-day window. Report 21, 30, 60, and 90 days as a
  sensitivity analysis.

### `deid`

- Read the clinical, imaging, and link tables.
- Replace patient and visit identifiers with salted SHA-256 hashes. The salt is
  read from `OUARGLA_DEID_SALT` and is never stored in the repository.
- Drop direct identifiers (patient folder, doctor, region, full birth date).
- Redact phone-like and long digit sequences from free text.
- Rewrite image paths to `images/<image_id>`. Copying is optional with
  `--copy-crops`; use `--crops-root` when the source paths are not portable.
- Add `release_tier` to every table.
- Write `patients.csv`, `visits.csv`, `diagnoses.csv`, `scans.csv`, and
  `links.csv` to the release directory.
- The default tier is `internal`. Use `--tier public` only after consent review.

Image redaction for scanned records is a v2 task.

### `assemble`

- Validate the de-identified tables with Pydantic models.
- Build one shared, patient-level, multi-label stratified split.
- Expose two task views in `splits.csv`:
  - scan-level multi-label, using linked scan labels;
  - patient-level single-label, using the latest scan per patient.
- Flag rare labels with fewer than 3 patients and keep them out of test-only
  roles where possible.
- Copy images from `--images-root` into `release/images`. Use `--metadata-only`
  for a tables-only release.
- Write the datasheet, Croissant metadata, release metadata, and checksums,
  including image checksums.
- Optionally export Parquet.

### `qc`

- Check required tables, unique IDs, foreign keys, and split coverage.
- Check image coverage and that crop directories exist.
- Check label coverage and image-plus-label coverage.
- Check split eligibility and per-label support.
- Warn on crops under 5 KB.
- Report missing values.
- Optionally verify checksums, including images.
- Use `--metadata-only` for a tables-only release.

### `benchmark`

- Export one manifest per task and input track from a frozen release.
- Tasks: `scan_multilabel`, `patient_singlelabel`.
- Tracks: `image_bscan`, `image_multicrop`, `metadata_only`, `fusion`.
- Each manifest contains image paths, labels, targets, split, and metadata.

### `benchmark-eval`

- Run a constant baseline from an exported manifest.
- Multi-label: training prevalence.
- Single-label: most frequent training class.
- Writes metrics, predictions, and config.

### `benchmark-train`

- Optional GPU training for image, metadata, and fusion tracks.
- Requires `uv sync --extra benchmark`.
- Supported models: ResNet-18 and EfficientNet-B0.
- Writes best checkpoint, metrics, history, and predictions.

## CLI

```bash
uv run ouargla inventory  --raw raw --snapshot YYYY-MM-DD
uv run ouargla clinical   --raw raw --manifest manifest/latest.jsonl --output-dir clinical
uv run ouargla imaging    --raw raw --manifest manifest/latest.jsonl --output-dir imaging --ocr rapidocr --workers 8 --resume --redo-no-template
uv run ouargla link       --imaging imaging/scans.csv --clinical clinical/visits.csv --output-dir links --window-days 30
uv run ouargla deid       --clinical clinical --imaging imaging/scans.csv --links links/links.csv --output-dir deid --tier internal
uv run ouargla assemble   --deid deid --output-dir release --version v1.1 --snapshot YYYY-MM-DD --images-root imaging/crops --link-window-days 30
uv run ouargla qc         --release release --output-dir qc --verify-checksums
uv run ouargla benchmark      --release release --output-dir benchmark --task scan_multilabel --track image_bscan
uv run ouargla benchmark-eval --manifest benchmark/scan_multilabel/image_bscan.csv --release release --output-dir results --task scan_multilabel --track image_bscan
uv sync --extra benchmark
uv run ouargla benchmark-train --manifest benchmark/scan_multilabel/image_bscan.csv --release release --output-dir results --task scan_multilabel --track image_bscan --model resnet18
```

## Dependencies

- OCR: RapidOCR (default, CPU) or EasyOCR (`--ocr easyocr`).
- GPU OCR: `--ocr easyocr --ocr-gpu` requires the `easyocr` extra and a
  CUDA-enabled PyTorch build.
- Benchmark training: `uv sync --extra benchmark` installs torch and
  torchvision. Metrics and the constant baseline need no GPU.
- Image processing: OpenCV, NumPy, Pillow.
- Data: CSV and JSON outputs; pandas/Pydantic for later stages.
- Packaging: `pyproject.toml`, managed with `uv`. OCR is an optional extra
  (`uv sync --extra ocr`).
