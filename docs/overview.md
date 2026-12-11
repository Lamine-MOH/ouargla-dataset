# Overview

The dataset is collected at the Algeria-Cuba Friendship Specialized
Ophthalmology Hospital (EHO Ouargla), Ouargla, Algeria.

## Scope

### v1

- Optovue Retina Scan Duo OCT report screenshots (3165x1856).
- Clinical labels extracted from the hospital records: diagnosis, intra-ocular
  pressure, and visual acuity.
- Tasks: multi-label disease classification, DR proliferative /
  non-proliferative grading, glaucoma detection, central macular thickness
  regression, report and metadata extraction, image-quality classification.

## Components

1. A de-identified OCT and clinical dataset.
2. An open-source extraction pipeline (`src/ouargla/`).
3. A benchmark on patient-level splits.
4. A paper describing the dataset, pipeline, and results.

## Limitations

- The imaging source is report screenshots, not raw OCT volumes. Layer
  segmentation and volumetric analysis are out of scope.
- Labels are derived from free-text clinical records and are noisy.
- Glaucoma severity is not available in the source text for v1.
