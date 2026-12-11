# Dataset Schema

The released dataset is a set of flat tables (CSV or Parquet) plus a JSON
manifest and image folders.

```
patient -> visit (date) -> eye (OD/OS) -> scan (setting) -> B-scan crop
```

Diagnoses are recorded per visit and inherited by the scans of that visit.
Labels are multi-label.

## `patients.csv`

| Column | Type | Description |
|---|---|---|
| `patient_id` | string | Hashed identifier |
| `sex` | enum | `M`, `F`, `U` |
| `birth_year` | int | Year only |
| `age_at_first_scan` | int | Derived |
| `region` | string | Wilaya only |
| `collection` | string | Source collection tag |

## `visits.csv`

| Column | Type | Description |
|---|---|---|
| `visit_id` | string | Patient + date + service |
| `patient_id` | string | FK to patients |
| `date` | date | ISO 8601 |
| `service` | enum | `DR`, `Glaucoma` |
| `diagnosis_raw` | string | Original Spanish or French string |
| `diagnosis_norm` | list[string] | Normalised labels |
| `icd10` | list[string] | Optional mapping |
| `iop_od`, `iop_os` | float | Intra-ocular pressure (mmHg) |
| `va_od`, `va_os` | float or string | Visual acuity |
| `glaucoma_type` | string | Optional |

## `images.csv`

| Column | Type | Description |
|---|---|---|
| `image_id` | string | Stable hash of the source file |
| `patient_id` | string | FK |
| `visit_id` | string | FK, null if unlinked |
| `eye` | enum | `OD`, `OS`, `OU` |
| `device` | string | `optovue`, `topcon` |
| `setting` | string | `macula-radial-12`, `macula-line` |
| `scan_date` | date | From report OCR |
| `scan_time` | time | From report OCR |
| `serial_number` | string | From report OCR |
| `ssi` | float | Signal strength index |
| `focus`, `axial` | float | From report OCR |
| `central_thickness_um` | float | Numeric value from map or graph |
| `quality_flag` | enum | `ok`, `blur`, `missing`, `duplicate` |
| `source_file` | path | Relative path in the release |
| `crop_path` | path | Relative path of the B-scan crop |

## `manifest.jsonl`

One object per released file:

```json
{"sha256": "...", "path": "collection/service/patient_hash/image_id.jpg",
 "modality": "oct", "device": "optovue", "collection": "collection_tag",
 "collection_snapshot": "YYYY-MM-DD", "duplicate_of": null}
```

## `splits.csv`

| Column | Description |
|---|---|
| `patient_id` | Split unit |
| `split` | `train`, `val`, `test` |
| `stratum` | Primary label and service |

## Auxiliary files

- `labels_dictionary.csv`: label definitions and mappings.
- `diagnosis_mapping.csv`: raw diagnosis to normalised labels.
- `datasheet.md`: dataset datasheet.
- `croissant.json`: Croissant metadata.
- `checksums.sha256`: release integrity.

## Identifiers

Patient identifiers are replaced with salted SHA-256 hashes. The salt is not
distributed. File names in the release use `image_id`. Direct identifiers are
removed from text and redacted in images.
