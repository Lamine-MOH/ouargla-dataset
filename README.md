# Ouargla Dataset

This project builds an ophthalmology dataset from the Algeria-Cuba Friendship
Specialized Ophthalmology Hospital (EHO Ouargla), in Ouargla, Algeria. It
includes a reproducible extraction pipeline and a benchmark of deep-learning
methods.

The dataset is under preparation. Only de-identified data will be released, and
access terms will be announced at release.

## Documentation

- [Overview](docs/overview.md)
- [Dataset schema](docs/schema.md)
- [Extraction pipeline](docs/pipeline.md)
- [Label definitions](docs/labels.md)
- [Reproducibility](docs/reproducibility.md)
- [Data availability](docs/data-availability.md)

## Repository layout

```
.
├─ docs/        # public documentation
├─ src/ouargla/ # extraction pipeline (in progress)
├─ configs/     # layout templates and label mappings
└─ tests/       # tests
```

Collection and processed data are kept outside this repository.
