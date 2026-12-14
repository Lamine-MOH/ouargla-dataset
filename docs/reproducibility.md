# Reproducibility

## Manifests and checksums

- `manifest.jsonl` records every file with SHA-256, modality, device, collection,
  snapshot, and duplicate reference.
- `checksums.sha256` covers the tables, metadata files, and image crops.
- Re-running the pipeline on the same manifest and de-identification
  configuration reproduces the same identifiers and tables.

## Environment

- Managed with `uv`; dependencies are pinned in `pyproject.toml` and a lockfile.

```bash
uv sync
uv run pytest
uv run ouargla --help
```

## Packaging

- `src/ouargla/` layout, installable as a package.
- CLI entry point `ouargla`.
- `release.json` records the version, snapshot, tier, seed, counts, coverage,
  task definitions, and link window.

## Documentation artifacts

- `datasheet.md`: motivation, composition, tasks, collection, preprocessing,
  uses, distribution, maintenance, limitations.
- `croissant.json`: Croissant metadata.
- `release.json`: machine-readable release metadata.
- `checksums.sha256`: integrity manifest.

## Splits

- `splits.csv` is generated once per release.
- Splits are patient-level and multi-label stratified.
- One shared split drives the scan-level and patient-level task views.
- Random seeds and split fractions are recorded in `release.json`.

## Testing

- Unit tests for each parser and for schema validation.
- Fixture tests on synthetic tables and images.
- Lint and tests run with `uv`; no data is stored in the repository.

## Release artifacts

1. Code repository with public documentation.
2. Dataset archive with checksums.
3. Croissant metadata.
4. Benchmark harness, configurations, and results.
