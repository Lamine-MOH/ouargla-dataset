# Label Definitions

Labels come from free-text diagnoses in the hospital records. The text is in
Spanish and French and is recorded per consultation. Images inherit the labels
of the matching visit.

## v1 labels

| Label | Description | Text evidence |
|---|---|---|
| `glaucoma` | Any glaucoma diagnosis | `glaucoma` |
| `glaucoma_suspect` | Suspicion or ocular hypertension | `sospecha de glaucoma` |
| `dr` | Any diabetic retinopathy | `retinopatia diabetica` |
| `dr_pdr` | Proliferative DR | `RDP`, `proliferativa` |
| `dr_npdr` | Non-proliferative DR | `RDNP`, `no proliferativa` |
| `dme` | Diabetic macular oedema | `edema macular diabetico`, `EMD` |
| `amd` | Age-related macular degeneration | `DMAE`, `DMLA` |
| `cataract` | Cataract | `catarat`, `cataracte` |
| `other_retinal` | CRVO, detachment, myopia, maculopathy | mixed |
| `normal` | No pathology | `sano`, `sin patologia` |

`glaucoma` and `glaucoma_suspect` are kept separate because the records
distinguish them.

## Availability

- DR proliferative and non-proliferative are recovered from `RDP`, `RDNP`, and
  proliferative terms. DME is recovered from `EMD`, `DME`, and macular diabetic
  terms.
- Non-proliferative DR support is small. Treat staging results as limited.
- Glaucoma presence and suspicion are recoverable.
- Glaucoma severity is not available in the text for v1. Staging requires
  clinical grading, which is not recorded. Severity is out of scope.
- Fine-grained ETDRS DR severity is not available. Only proliferative versus
  non-proliferative is used.

## Mapping

The default rules live in `src/ouargla/ontology.py`. They match Spanish and
French terms and short clinical codes, and combine matches into a multi-label
set.

- Glaucoma terms and `HTO` map to `glaucoma` or `glaucoma_suspect`.
- `RDP` / `RDNP` map to `dr` plus `dr_pdr` or `dr_npdr`;
  "retinopatia diabetica" maps to `dr`.
- `EMD` / `DME` map to `dme`; `DMAE` / `DMLA` map to `amd`.
- "catarata" / "cataracte" map to `cataract`.
- Unspecified retinal terms map to `other_retinal`.

Unlabelled diagnosis strings are written to `unmapped_diagnoses.csv` for review.

## Linking labels to scans

- Read the consultation dates and the scan date from the report.
- Match each scan to the nearest visit within a window. The pipeline default is
  7 days; the release uses 30 days.
- Prefer a labelled visit, then the nearest visit, then the latest visit.
- `linked` records that a visit was found. `has_label` records that the linked
  visit has labels. A scan can be linked to an unlabelled visit.
- Scans without a label are kept with `has_label = false` and are excluded from
  supervised benchmarks.
- Reported label coverage is lower than linked coverage. Widen the window for
  sensitivity analysis and report both.

## Label quality

- Primary labels are derived from records and are noisy.
- A clinician audit on a sample can estimate label noise.
- Benchmarks report the label source.

## Language

- Normalise accents and case before matching.
- Keep Spanish and French variants.
- Keep the raw string in `diagnosis_raw`.
