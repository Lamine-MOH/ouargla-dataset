"""Evaluation metrics for the benchmark.

Pure NumPy implementations so metrics can run without scikit-learn. Training
code is optional and lives in `benchmark_train.py`.
"""

from __future__ import annotations

import numpy as np


def _binary_arrays(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=int).ravel()
    score = np.asarray(y_score, dtype=float).ravel()
    if true.shape != score.shape:
        raise ValueError("y_true and y_score must have the same shape")
    mask = np.isfinite(score)
    return true[mask], score[mask]


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        ranks[order[index : end + 1]] = (index + end + 2) / 2.0
        index = end + 1
    return ranks


def roc_auc(y_true, y_score) -> float | None:
    """Rank-based ROC AUC. Returns None when only one class is present."""
    true, score = _binary_arrays(y_true, y_score)
    positives = true == 1
    n_pos = int(positives.sum())
    n_neg = len(true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(score)
    return float(
        (ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0)
        / (n_pos * n_neg)
    )


def average_precision(y_true, y_score) -> float | None:
    """Area under the precision-recall curve, with tied-score grouping."""
    true, score = _binary_arrays(y_true, y_score)
    positives = true == 1
    n_pos = int(positives.sum())
    if n_pos == 0:
        return None
    previous_recall = 0.0
    result = 0.0
    for threshold in np.unique(score)[::-1]:
        predicted = score >= threshold
        tp = int((predicted & positives).sum())
        fp = int((predicted & ~positives).sum())
        if tp + fp == 0:
            continue
        recall = tp / n_pos
        precision = tp / (tp + fp)
        result += (recall - previous_recall) * precision
        previous_recall = recall
    return float(result)


def binary_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    true, score = _binary_arrays(y_true, y_score)
    predicted = score >= threshold
    positives = true == 1
    tp = int((predicted & positives).sum())
    fp = int((predicted & ~positives).sum())
    fn = int((~predicted & positives).sum())
    tn = int((~predicted & ~positives).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision is not None and sensitivity is not None and precision + sensitivity
        else 0.0
    )
    accuracy = (tp + tn) / len(true) if len(true) else None
    return {
        "support": int(positives.sum()),
        "negatives": int((~positives).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "accuracy": accuracy,
        "auroc": roc_auc(true, score),
        "auprc": average_precision(true, score),
    }


def multilabel_metrics(
    y_true,
    y_score,
    labels: list[str],
    threshold: float = 0.5,
) -> dict:
    """Per-label and macro/micro metrics for a multi-label matrix."""
    true = np.asarray(y_true, dtype=int)
    score = np.asarray(y_score, dtype=float)
    if true.shape != score.shape or true.shape[1] != len(labels):
        raise ValueError("y_true and y_score must match labels")

    per_label = {}
    for index, label in enumerate(labels):
        per_label[label] = binary_metrics(
            true[:, index], score[:, index], threshold=threshold
        )

    support_labels = [
        label for label in labels if per_label[label]["support"] > 0
    ]
    auroc_labels = [
        label for label in labels if per_label[label]["auroc"] is not None
    ]
    ap_labels = [
        label for label in labels if per_label[label]["auprc"] is not None
    ]
    macro_auroc = (
        float(np.mean([per_label[label]["auroc"] for label in auroc_labels]))
        if auroc_labels
        else None
    )
    macro_auprc = (
        float(np.mean([per_label[label]["auprc"] for label in ap_labels]))
        if ap_labels
        else None
    )
    macro_f1 = (
        float(np.mean([per_label[label]["f1"] for label in support_labels]))
        if support_labels
        else None
    )
    micro_auroc = roc_auc(true.ravel(), score.ravel())
    micro_auprc = average_precision(true.ravel(), score.ravel())
    return {
        "per_label": per_label,
        "macro_auroc": macro_auroc,
        "macro_auprc": macro_auprc,
        "macro_f1": macro_f1,
        "micro_auroc": micro_auroc,
        "micro_auprc": micro_auprc,
        "support": {label: per_label[label]["support"] for label in labels},
    }


def singlelabel_metrics(
    y_true,
    y_pred,
    labels: list[str],
    y_score=None,
) -> dict:
    """Accuracy, per-class metrics, macro F1, and optional AUC per class."""
    true = np.asarray(y_true, dtype=int).ravel()
    pred = np.asarray(y_pred, dtype=int).ravel()
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for actual, predicted in zip(true, pred, strict=False):
        cm[actual, predicted] += 1

    per_class = {}
    f1_values = []
    for position, label in enumerate(labels):
        tp = int(cm[position, position])
        fp = int(cm[:, position].sum() - tp)
        fn = int(cm[position, :].sum() - tp)
        support = int(cm[position, :].sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0
        )
        if support > 0:
            f1_values.append(f1)
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    result = {
        "accuracy": float((true == pred).mean()) if len(true) else None,
        "macro_f1": float(np.mean(f1_values)) if f1_values else None,
        "per_class": per_class,
        "confusion": cm.tolist(),
        "labels": labels,
    }
    if y_score is not None:
        scores = np.asarray(y_score, dtype=float)
        per_class_auc = {}
        for position, label in enumerate(labels):
            if position >= scores.shape[1]:
                continue
            per_class_auc[label] = roc_auc(
                (true == position).astype(int), scores[:, position]
            )
        valid = [value for value in per_class_auc.values() if value is not None]
        result["per_class_auroc"] = per_class_auc
        result["macro_auroc"] = float(np.mean(valid)) if valid else None
    return result


def expected_calibration_error(
    y_true, y_score, bins: int = 10
) -> float | None:
    true, score = _binary_arrays(y_true, y_score)
    if len(true) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (score >= lower) & (score <= upper)
        else:
            mask = (score >= lower) & (score < upper)
        if not mask.any():
            continue
        confidence = np.where(score[mask] >= 0.5, score[mask], 1 - score[mask])
        correct = (score[mask] >= 0.5) == (true[mask] == 1)
        total += (
            mask.sum() / len(true) * float(np.abs(correct.mean() - confidence.mean()))
        )
    return float(total)


def brier_score(y_true, y_score) -> float | None:
    """Mean squared error for binary or multi-label probabilities."""
    true = np.asarray(y_true, dtype=float)
    score = np.asarray(y_score, dtype=float)
    if true.shape != score.shape:
        raise ValueError("y_true and y_score must have the same shape")
    if true.size == 0:
        return None
    return float(np.mean((score - true) ** 2))


def multiclass_brier_score(y_true, y_score) -> float | None:
    """Multiclass Brier score: mean sum of squared class errors per sample."""
    true = np.asarray(y_true, dtype=int).ravel()
    score = np.asarray(y_score, dtype=float)
    if score.ndim != 2 or score.shape[0] != len(true):
        raise ValueError("y_score must have shape (n_samples, n_classes)")
    if len(true) == 0:
        return None
    if true.min() < 0 or true.max() >= score.shape[1]:
        raise ValueError("y_true contains an out-of-range class index")
    onehot = np.zeros_like(score)
    onehot[np.arange(len(true)), true] = 1.0
    return float(np.mean(np.sum((score - onehot) ** 2, axis=1)))


def multiclass_expected_calibration_error(
    y_true, y_score, bins: int = 10
) -> float | None:
    """Top-label expected calibration error for single-label probabilities."""
    true = np.asarray(y_true, dtype=int).ravel()
    score = np.asarray(y_score, dtype=float)
    if score.ndim != 2 or score.shape[0] != len(true):
        raise ValueError("y_score must have shape (n_samples, n_classes)")
    if len(true) == 0:
        return None
    if true.min() < 0 or true.max() >= score.shape[1]:
        raise ValueError("y_true contains an out-of-range class index")
    confidence = score.max(axis=1)
    correct = score.argmax(axis=1) == true
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        if not mask.any():
            continue
        total += (
            mask.sum()
            / len(confidence)
            * float(np.abs(correct[mask].mean() - confidence[mask].mean()))
        )
    return float(total)


def bootstrap_ci(
    y_true,
    y_score,
    metric,
    groups=None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI. Resample groups when provided."""
    true = np.asarray(y_true)
    score = np.asarray(y_score)
    rng = np.random.default_rng(seed)
    values = []
    if groups is not None:
        group_values = np.asarray(groups)
        unique = np.unique(group_values)
        for _ in range(n_boot):
            sample = rng.choice(unique, size=len(unique), replace=True)
            indices = np.concatenate(
                [np.where(group_values == group)[0] for group in sample]
            )
            value = metric(true[indices], score[indices])
            if value is not None:
                values.append(value)
    else:
        for _ in range(n_boot):
            indices = rng.integers(0, len(true), size=len(true))
            value = metric(true[indices], score[indices])
            if value is not None:
                values.append(value)
    if not values:
        return None, None
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)
