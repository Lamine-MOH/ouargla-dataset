# Reproducibility

## Manifests and checksums

- `manifest.jsonl` records every file with SHA-256, modality, device, collection,
  snapshot, and duplicate reference.
- `checksums.sha256` covers each released archive.
- Re-running the pipeline on the same manifest reproduces the same tables.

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
- The version is written to every output table.

## Documentation artifacts

- `datasheet.md`: motivation, composition, collection, preprocessing, uses,
  distribution, maintenance.
- `croissant.json`: Croissant metadata.
- `labels_dictionary.csv`: label definitions and mappings.
- `CHANGELOG.md`: per-release changes.

## Splits

- `splits.csv` is generated once per release.
- Splits are patient-level and stratified.
- Random seeds are recorded.

## Testing

- Unit tests for each parser and for schema validation.
- Fixture tests on a small de-identified sample.
- CI runs lint and tests. No data is stored in CI.

## Release artifacts

1. Code repository with public documentation.
2. Dataset archive with checksums.
3. Croissant metadata.
4. Baseline checkpoints, if the license allows.
5. Benchmark harness and configs.
