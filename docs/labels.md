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

- DR proliferative / non-proliferative and DME are recoverable from the text
  through the `RDP` and `RDNP` codes.
- Glaucoma presence and suspicion are recoverable.
- Glaucoma severity is not available in the text for v1. Staging requires
  clinical grading, which is not recorded. Severity is out of scope.
- Fine-grained ETDRS DR severity is not available. Only proliferative versus
  non-proliferative is used.

## Mapping

1. Maintain `configs/ontology/diagnosis_mapping.csv` with columns
   `raw_pattern, match_type, labels, priority`.
2. Map the most frequent strings first.
3. Apply rules in priority order and combine results into a multi-label set.
4. Send unmapped or ambiguous strings to `unmapped.csv` for review.

Example rows:

```csv
raw_pattern,match_type,labels,priority
Glaucoma Cronico Simple,exact,glaucoma,10
Sospecha de glaucoma,exact,glaucoma_suspect,10
RDP,contains,dr;dr_pdr,20
RDNP,contains,dr;dr_npdr,20
EMD,contains,dme,20
DMAE,contains,amd,20
Catarata,contains,cataract,20
otro,exact,,0
```

## Linking labels to scans

- Read the consultation dates and the scan date from the report.
- Match each scan to the nearest visit within a window (default 7 days).
- If several visits fall in the window, take the union of their labels and
  record the ambiguity.
- Scans with no matching visit are kept with `label_status = unlinked` and are
  excluded from supervised benchmarks.

## Label quality

- Primary labels are derived from records and are noisy.
- A clinician audit on a sample can estimate label noise.
- Benchmarks report the label source.

## Language

- Normalise accents and case before matching.
- Keep Spanish and French variants.
- Keep the raw string in `diagnosis_raw`.
