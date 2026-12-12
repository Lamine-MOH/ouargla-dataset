import pytest

from ouargla.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "ouargla" in capsys.readouterr().out


def test_commands_are_stubs_for_now():
    assert main(["qc", "--version", "v1.0"]) == 1
    assert main(["clinical", "--manifest", "missing.jsonl"]) == 1


def test_inventory_missing_raw(tmp_path):
    code = main(
        ["inventory", "--raw", str(tmp_path / "missing"), "--snapshot", "s"]
    )
    assert code == 1


def test_inventory_runs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    output_dir = tmp_path / "manifest"
    code = main(
        [
            "inventory",
            "--raw",
            str(raw),
            "--snapshot",
            "s",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    assert (output_dir / "s.jsonl").exists()


def test_missing_command_exits():
    with pytest.raises(SystemExit):
        main([])
