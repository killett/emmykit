"""The command line: ``python -m emmykit``.

emmykit is a library, so this only says which version is installed, which
commands there are and where the documentation is.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from emmykit._version import __version__

_OVERVIEW = f"""\
emmykit {__version__}
Personal Python utilities, to be imported by your own programs.

Commands:
  python -m emmykit.llm    refresh, list and check the data on language models

Documentation: https://github.com/killett/emmykit"""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments; those of the process if None.

    Returns:
        The exit code.

    Raises:
        SystemExit: For ``--help``, ``--version`` and arguments that are not known.
    """
    parser = argparse.ArgumentParser(
        prog="python -m emmykit",
        description="Say which version of emmykit is installed, and which commands there are.",
    )
    parser.add_argument("--version", action="version", version=f"emmykit {__version__}")
    parser.parse_args(argv)
    print(_OVERVIEW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
