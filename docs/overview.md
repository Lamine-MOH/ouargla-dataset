# Overview

The dataset is collected at the Algeria-Cuba Friendship Specialized
Ophthalmology Hospital (EHO Ouargla), Ouargla, Algeria.

## Scope

### v1

- Optovue Retina Scan Duo OCT report screenshots (3165x1856).
- Clinical diagnoses extracted from the hospital records.
- Scan metadata from report headers: setting, eye, date, time, signal strength,
  focus, and axial length.
- Tasks supported by the current release:
  - Scan-level multi-label classification: glaucoma, glaucoma suspect, DR,
    DR proliferative, DR non-proliferative, DME, AMD, cataract, other retinal.
  - Glaucoma detection.
  - DR detection.
  - Patient-level single-label classification as a secondary view.

The release does not support central macular thickness regression, visual
acuity prediction, or image-quality classification. Intra-ocular pressure is
present for only a small fraction of visits.

DR proliferative and non-proliferative labels exist, but non-proliferative
support is small. Report staging results with that limitation.

## Components

1. A de-identified OCT and clinical dataset with image crops.
2. An open-source extraction pipeline (`src/ouargla/`).
3. A benchmark on patient-level splits.
4. A paper describing the dataset, pipeline, and results.

## Limitations

- The imaging source is report screenshots, not raw OCT volumes. Layer
  segmentation and volumetric analysis are out of scope.
- Labels are derived from free-text clinical records and are noisy.
- Label coverage is partial: many scans have no labelled visit within the
  release window.
- Some scans have no image crops; the release records this explicitly.
- Glaucoma severity is not available in the source text for v1.
- There are no healthy controls and no image-quality labels.
- Public release requires consent review, date handling, and text and image
  review.
