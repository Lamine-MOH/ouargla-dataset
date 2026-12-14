import numpy as np

from ouargla.metrics import (
    average_precision,
    binary_metrics,
    bootstrap_ci,
    expected_calibration_error,
    multilabel_metrics,
    roc_auc,
    singlelabel_metrics,
)


def test_roc_auc_perfect_and_inverted():
    y = [0, 0, 1, 1]
    assert roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_roc_auc_ties():
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert roc_auc([0], [0.5]) is None


def test_average_precision():
    assert average_precision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert average_precision([0, 1], [0.5, 0.5]) == 0.5


def test_binary_metrics():
    result = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert result["tp"] == 2
    assert result["tn"] == 2
    assert result["sensitivity"] == 1.0
    assert result["specificity"] == 1.0
    assert result["f1"] == 1.0


def test_multilabel_metrics():
    true = np.array([[1, 0], [1, 1], [0, 0]])
    score = np.array([[0.9, 0.1], [0.8, 0.7], [0.2, 0.3]])
    result = multilabel_metrics(true, score, ["a", "b"])
    assert result["per_label"]["a"]["support"] == 2
    assert result["per_label"]["b"]["support"] == 1
    assert result["macro_auroc"] == 1.0
    assert result["micro_auroc"] is not None


def test_singlelabel_metrics():
    result = singlelabel_metrics(
        [0, 1, 1, 2], [0, 1, 2, 2], ["a", "b", "c"]
    )
    assert result["accuracy"] == 0.75
    assert result["per_class"]["a"]["f1"] == 1.0
    assert result["per_class"]["b"]["support"] == 2
    assert result["macro_f1"] is not None


def test_expected_calibration_error():
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0
    assert expected_calibration_error([0, 0], [0.9, 0.9]) is not None


def test_bootstrap_ci():
    y = [0, 0, 1, 1]
    score = [0.1, 0.2, 0.8, 0.9]
    lower, upper = bootstrap_ci(y, score, roc_auc, n_boot=20, seed=1)
    assert lower is not None
    assert upper is not None
    assert lower <= upper
