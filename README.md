# Ouargla Dataset

This project builds an ophthalmology dataset from the Algeria-Cuba Friendship
Specialized Ophthalmology Hospital (EHO Ouargla), in Ouargla, Algeria. It
includes an extraction pipeline and benchmark code.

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
├─ src/ouargla/ # extraction pipeline
├─ configs/     # layout templates and label mappings
└─ tests/       # tests
```

Data is not stored in this repository.

## License

The source code is licensed under the MIT License. See [LICENSE](LICENSE).

Dataset tables, image crops, and clinical records are not included in this
repository and are governed separately.
