import pytest

from ouargla.aliases import canonical_patient_id, load_patient_aliases


def test_load_patient_aliases(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_text(
        "source_patient_id,canonical_patient_id\n"
        "2026.12.16:DR:1,2026.12.10:DR:1\n"
    )
    aliases = load_patient_aliases(path)
    assert aliases == {"2026.12.16:DR:1": "2026.12.10:DR:1"}
    assert canonical_patient_id("2026.12.16:DR:1", aliases) == "2026.12.10:DR:1"
    assert canonical_patient_id("2026.12.16:DR:2", aliases) == "2026.12.16:DR:2"


def test_load_patient_aliases_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_patient_aliases(tmp_path / "missing.csv")


def test_load_patient_aliases_missing_columns(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_text("source_patient_id\n2026.12.16:DR:1\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_patient_aliases(path)
