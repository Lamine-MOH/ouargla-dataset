# Dataset Schema

The release is a set of flat tables (CSV, with optional Parquet), image folders,
and metadata files.

```
patient -> visit -> scan -> eye -> crop
```

Diagnoses are recorded per visit. A scan receives the labels of the linked
visit. Labels are multi-label and stored as semicolon-separated values.

## `patients.csv`

| Column | Description |
|---|---|
| `patient_id` | Salted hash |
| `sex` | `M`, `F`, or `U` |
| `birth_year` | Year only |
| `collection` | Source collection tag |
| `release_tier` | Access tier recorded for the row |

## `visits.csv`

| Column | Description |
|---|---|
| `visit_id` | Salted hash |
| `patient_id` | FK to patients |
| `date` | ISO 8601 |
| `time` | `HH:MM:SS`, may be empty |
| `event_type` | Consultation type |
| `diagnosis_raw` | Original Spanish or French text |
| `diagnosis_norm` | Semicolon-separated labels |
| `conduct` | Treatment text |
| `iop_od`, `iop_os` | Intra-ocular pressure, mostly empty |
| `source` | `consultas`, `archivo`, or `consulta` |
| `release_tier` | Access tier recorded for the row |

## `diagnoses.csv`

| Column | Description |
|---|---|
| `visit_id` | FK to visits |
| `patient_id` | FK to patients |
| `date` | ISO 8601 |
| `diagnosis_raw` | Original text |
| `label` | One normalised label |
| `source` | Source table |
| `release_tier` | Access tier recorded for the row |

## `scans.csv`

| Column | Description |
|---|---|
| `image_id` | Stable scan identifier |
| `report_id` | Report identifier |
| `patient_id` | FK to patients |
| `collection` | Source collection tag |
| `eye` | `OD` or `OS` |
| `layout` | `both`, `single`, or `unknown` |
| `setting` | `macula-radial-12`, `macula-line`, or `macula-map-X-Y` |
| `scan_date` | From report OCR |
| `scan_time` | From report OCR |
| `ssi` | Signal strength index |
| `focus` | From report OCR |
| `axial` | Axial length mode |
| `n_crops` | Number of saved crops |
| `crop_dir` | `images/<image_id>`, empty when no crops exist |
| `release_tier` | Access tier recorded for the row |

## `links.csv`

| Column | Description |
|---|---|
| `image_id` | FK to scans |
| `patient_id` | FK to patients |
| `eye` | `OD` or `OS` |
| `scan_date` | Scan date |
| `visit_id` | Linked visit, empty when unlinked |
| `visit_date` | Linked visit date |
| `delta_days` | Absolute day difference |
| `diagnosis_norm` | Labels from the linked visit, may be empty |
| `linked` | A visit was found within the window |
| `has_label` | The linked visit has at least one label |
| `link_status` | `linked_labelled`, `linked_unlabelled`, or `unlinked` |
| `release_tier` | Access tier recorded for the row |

`linked` and `has_label` differ. A scan can be linked to an unlabelled visit.

## `splits.csv`

Patient-level, shared by both task views. No patient appears in more than one
split.

| Column | Description |
|---|---|
| `patient_id` | Split unit |
| `split` | `train`, `val`, or `test` |
| `stratum` | Primary label, retained for compatibility |
| `primary_label` | Highest-priority patient label |
| `label_set` | Semicolon-separated patient labels |
| `latest_image_id` | Latest scan with crops, input for the patient task |
| `eligible_multilabel` | Patient has an image and a label |
| `eligible_singlelabel` | Patient has a primary label and an image |
| `rare` | Patient has a label with fewer than 3 patients |

## `images/`

One directory per scan with crops: `images/<image_id>/`. File names identify
the region, for example `SLO-Fundus.png`, `Thickness-Map.png`,
`Thickness-Graph.png`, and `HD-B-scans.png`. Region sets differ by setting.

## `manifest.jsonl`

One object per scanned raw file:

```json
{"sha256": "...", "path": "collection/service/patient_folder/file.jpg",
 "size_bytes": 0, "modality": "optovue_oct", "device": "optovue",
 "file_type": "jpg", "collection": "collection_tag", "service": "DR",
 "patient_folder": "id", "collection_snapshot": "YYYY-MM-DD",
 "duplicate_of": null}
```

## `release.json`

Release metadata: version, snapshot, tier, seed, split fractions, counts,
coverage, label counts, task counts, rare labels, and link window.

## Auxiliary files

- `datasheet.md`: dataset datasheet.
- `croissant.json`: Croissant metadata.
- `checksums.sha256`: integrity for tables, metadata, and images.
- `release.json`: release metadata.

## Identifiers

Patient and visit identifiers are replaced with salted hashes. The salt is not
distributed. Direct identifiers are removed from tables. Image crops are
selected regions of report screenshots; some crop regions can include report
header or footer areas. Image redaction is not implemented in v1.
