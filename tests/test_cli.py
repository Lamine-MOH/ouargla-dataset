import pytest

from ouargla.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "ouargla" in capsys.readouterr().out


def test_missing_inputs_return_error(tmp_path):
    assert main(["clinical", "--manifest", "missing.jsonl"]) == 1
    assert (
        main(
            [
                "qc",
                "--release",
                str(tmp_path / "missing"),
                "--output-dir",
                str(tmp_path / "qc"),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "assemble",
                "--deid",
                str(tmp_path / "missing"),
                "--output-dir",
                str(tmp_path / "release"),
                "--version",
                "v0",
            ]
        )
        == 1
    )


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
