"""Constant baselines for exported benchmark manifests.

The constant baseline ignores inputs. It predicts training prevalence for
multi-label tasks and the most frequent training class for single-label tasks.
It validates the manifest, split, metric, and results pipeline without a GPU.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from ouargla.benchmark import TARGET_LABELS
from ouargla.metrics import (
    bootstrap_ci,
    multilabel_metrics,
    singlelabel_metrics,
)

RESULT_FIELDS = ["patient_id", "image_id", "split", "labels"]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_rows(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row.get("split") == split]


def _multi_constant(
    rows: list[dict], labels: list[str], threshold: float, n_boot: int
) -> tuple[dict, list[dict]]:
    train = _split_rows(rows, "train")
    prevalence = {
        label: (
            sum(int(row.get(label, "0")) for row in train) / len(train)
            if train
            else 0.0
        )
        for label in labels
    }
    predictions = []
    metrics: dict[str, dict] = {}
    for split in ("val", "test"):
        split_rows = _split_rows(rows, split)
        if not split_rows:
            continue
        y_true = [[int(row.get(label, "0")) for label in labels] for row in split_rows]
        y_score = [[prevalence[label] for label in labels] for _ in split_rows]
        result = multilabel_metrics(y_true, y_score, labels, threshold=threshold)
        groups = [row["patient_id"] for row in split_rows]

        def macro_f1(true, score):
            return multilabel_metrics(
                true, score, labels, threshold=threshold
            )["macro_f1"]

        lower, upper = bootstrap_ci(
            y_true, y_score, macro_f1, groups=groups, n_boot=n_boot
        )
        result["macro_f1_ci"] = [lower, upper]
        metrics[split] = result
        if split == "test":
            for row in split_rows:
                output = {
                    "patient_id": row["patient_id"],
                    "image_id": row["image_id"],
                    "split": split,
                    "labels": row.get("labels", ""),
                }
                for label in labels:
                    output[f"{label}_score"] = prevalence[label]
                    output[f"{label}_pred"] = int(prevalence[label] >= threshold)
                predictions.append(output)
    return metrics, predictions


def _single_constant(
    rows: list[dict], threshold: float, n_boot: int
) -> tuple[dict, list[dict], list[str], dict]:
    train = _split_rows(rows, "train")
    labels = sorted(
        {row.get("primary_label", "") for row in rows if row.get("primary_label")}
    )
    if not labels:
        raise ValueError("no primary labels in manifest")
    index = {label: position for position, label in enumerate(labels)}
    counts = Counter(row.get("primary_label", "") for row in train)
    majority = counts.most_common(1)[0][0] if counts else labels[0]
    scores = [counts.get(label, 0) / len(train) if train else 0.0 for label in labels]
    predictions = []
    metrics: dict[str, dict] = {}
    for split in ("val", "test"):
        split_rows = _split_rows(rows, split)
        if not split_rows:
            continue
        y_true = [index[row.get("primary_label", majority)] for row in split_rows]
        y_pred = [index[majority] for _ in split_rows]
        y_score = [scores for _ in split_rows]
        result = singlelabel_metrics(y_true, y_pred, labels, y_score=y_score)
        groups = [row["patient_id"] for row in split_rows]

        def accuracy(true, pred):
            return float((true == pred).mean())

        valid = [index[row.get("primary_label", majority)] for row in split_rows]
        lower, upper = bootstrap_ci(
            valid,
            y_pred,
            accuracy,
            groups=groups,
            n_boot=n_boot,
        )
        result["accuracy_ci"] = [lower, upper]
        metrics[split] = result
        if split == "test":
            for row in split_rows:
                output = {
                    "patient_id": row["patient_id"],
                    "image_id": row["image_id"],
                    "split": split,
                    "labels": row.get("labels", ""),
                    "primary_label": row.get("primary_label", ""),
                    "predicted_label": majority,
                }
                for label, score in zip(labels, scores, strict=False):
                    output[f"score_{label}"] = score
                predictions.append(output)
    return metrics, predictions, labels, {
        "majority_class": majority,
        "train_counts": dict(counts),
        "scores": dict(zip(labels, scores, strict=False)),
    }


def run_constant_baseline(
    manifest_path: Path,
    release_dir: Path,
    output_dir: Path,
    task: str,
    track: str,
    threshold: float = 0.5,
    n_boot: int = 200,
) -> dict:
    """Evaluate a constant baseline and write metrics and predictions."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release not found: {release_dir}")
    rows = _read_csv(manifest_path)
    if not rows:
        raise ValueError("manifest is empty")
    release = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    version = release.get("version", "unknown")
    output = (
        output_dir
        / version
        / task
        / track
        / "constant"
        / "seed0"
    )
    output.mkdir(parents=True, exist_ok=True)

    if task == "scan_multilabel":
        labels = [label for label in TARGET_LABELS if label in rows[0]]
        metrics, predictions = _multi_constant(
            rows, labels, threshold, n_boot
        )
        config = {"task": task, "track": track, "threshold": threshold}
        label_info = {
            label: sum(int(row.get(label, "0")) for row in rows)
            for label in labels
        }
    elif task == "patient_singlelabel":
        metrics, predictions, labels, label_info = _single_constant(
            rows, threshold, n_boot
        )
        config = {"task": task, "track": track, "threshold": threshold}
    else:
        raise ValueError(f"unknown task: {task}")

    fields = list(predictions[0].keys()) if predictions else RESULT_FIELDS
    _write_csv(output / "predictions.csv", fields, predictions)
    report = {
        "version": version,
        "snapshot": release.get("snapshot", ""),
        "task": task,
        "track": track,
        "model": "constant",
        "seed": 0,
        "threshold": threshold,
        "manifest": manifest_path.as_posix(),
        "manifest_sha256": _sha(manifest_path),
        "release": release_dir.as_posix(),
        "release_sha256": _sha(release_dir / "release.json"),
        "config": config,
        "labels": labels,
        "support": label_info,
        "metrics": metrics,
    }
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "version": version,
        "task": task,
        "track": track,
        "rows": len(rows),
        "predictions": len(predictions),
        "output": output.as_posix(),
    }
