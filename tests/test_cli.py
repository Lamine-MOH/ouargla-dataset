import pytest

from ouargla.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "ouargla" in capsys.readouterr().out


def test_commands_are_stubs_for_now():
    assert main(["qc", "--version", "v1.0"]) == 1
    assert (
        main(["inventory", "--raw", "data/raw", "--snapshot", "2026-12-11"]) == 1
    )


def test_missing_command_exits():
    with pytest.raises(SystemExit):
        main([])
