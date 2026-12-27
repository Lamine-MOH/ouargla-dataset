import importlib.util

import pytest

from ouargla.benchmark_train import (
    METADATA_DIM,
    effective_max_crops,
    metadata_vector,
    run_training,
)


def test_metadata_vector():
    row = {
        "age": "50",
        "sex": "F",
        "ssi": "8",
        "focus": "-2.0",
        "axial": "Gullstrand",
        "setting": "macula-radial-12",
        "eye": "OD",
    }
    vector = metadata_vector(row)
    assert len(vector) == METADATA_DIM
    assert vector[0] == 0.5
    assert vector[9] == 1.0
    assert vector[11] == 1.0
    assert vector[15] == 1.0


def test_metadata_vector_missing():
    vector = metadata_vector({})
    assert len(vector) == METADATA_DIM
    assert vector[1] == 1.0
    assert vector[3] == 1.0
    assert vector[5] == 1.0
    assert vector[7] == 1.0
    assert vector[10] == 1.0
    assert vector[17] == 1.0


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None,
    reason="torch is installed",
)
def test_training_requires_torch(tmp_path):
    with pytest.raises(RuntimeError, match="torch"):
        run_training(
            tmp_path / "manifest.csv",
            tmp_path / "release",
            tmp_path / "results",
            "scan_multilabel",
            "image_bscan",
        )


def test_temperature_calibration_multilabel():
    from ouargla.benchmark_train import (
        calibration_nll,
        fit_temperature,
        temperature_scores,
    )

    logits = [[1.5, -0.5], [0.2, 0.8], [-0.3, 0.4]]
    targets = [[1, 0], [0, 1], [1, 0]]
    temperature = fit_temperature(logits, targets, "scan_multilabel")
    assert 0.05 <= temperature <= 20.0
    assert calibration_nll(
        logits, targets, "scan_multilabel", temperature
    ) <= calibration_nll(logits, targets, "scan_multilabel", 1.0) + 1e-9
    scores = temperature_scores(logits, "scan_multilabel", temperature)
    assert scores.shape == (3, 2)
    assert ((scores >= 0.0) & (scores <= 1.0)).all()


def test_temperature_calibration_singlelabel():
    from ouargla.benchmark_train import (
        calibration_nll,
        fit_temperature,
        temperature_scores,
    )

    logits = [[2.0, 0.1, -1.0], [0.0, 1.5, 0.2], [-0.5, 0.1, 1.2]]
    targets = [0, 1, 2]
    temperature = fit_temperature(logits, targets, "patient_singlelabel")
    assert 0.05 <= temperature <= 20.0
    assert calibration_nll(
        logits, targets, "patient_singlelabel", temperature
    ) <= calibration_nll(logits, targets, "patient_singlelabel", 1.0) + 1e-9
    scores = temperature_scores(logits, "patient_singlelabel", temperature)
    assert scores.shape == (3, 3)
    assert all(abs(row.sum() - 1.0) < 1e-6 for row in scores)

def test_effective_max_crops():
    assert effective_max_crops("metadata_only", 7) == 0
    assert effective_max_crops("image_bscan", 7) == 1
    assert effective_max_crops("image_multicrop", 7) == 7
    assert effective_max_crops("fusion", 6) == 6
    with pytest.raises(ValueError):
        effective_max_crops("unknown", 7)
    with pytest.raises(ValueError):
        effective_max_crops("fusion", -1)
