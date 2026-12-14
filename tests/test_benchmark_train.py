import importlib.util

import pytest

from ouargla.benchmark_train import METADATA_DIM, metadata_vector, run_training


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
