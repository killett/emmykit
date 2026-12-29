"""The command line of the package itself, ``python -m emmykit``."""

from __future__ import annotations

import subprocess
import sys

import pytest

import emmykit
from emmykit.__main__ import main
from tests._helpers import SRC_DIR


def test_the_package_runs_and_says_what_it_offers() -> None:
    """`python -m emmykit` prints the version, the other command and where to read more.

    Fails, with "'emmykit' is a package and cannot be directly executed", if the
    package has no `__main__`, or if the module does not call its `main()`.
    """
    result = subprocess.run(
        [sys.executable, "-m", "emmykit"],
        capture_output=True, text=True, cwd=SRC_DIR, check=False, timeout=60,
    )

    assert (result.returncode, result.stderr) == (0, "")
    lines = result.stdout.splitlines()
    assert lines[0] == f"emmykit {emmykit.__version__}"
    assert any(line.split()[:3] == ["python", "-m", "emmykit.llm"] for line in lines)
    assert lines[-1].endswith("https://github.com/killett/emmykit")


def test_version_option_prints_the_version_alone(capsys: pytest.CaptureFixture[str]) -> None:
    """`--version` gives one line that a script can read."""
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])

    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"emmykit {emmykit.__version__}\n"


def test_an_unknown_option_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    """A mistyped option is refused. Fails if the arguments are ignored."""
    with pytest.raises(SystemExit) as stopped:
        main(["--verison"])

    assert stopped.value.code == 2
    assert "--verison" in capsys.readouterr().err
