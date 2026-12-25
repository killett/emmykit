"""Store the ranking that the bundled catalogue and scores give.

The stored file is the review point for a change in which models get chosen:
``tests/test_llm_ranking.py`` fails while it differs from what the code computes
from the bundled snapshots.

Run it from the repository root::

    pixi run -q python tools/llm_ranking.py          # write the file
    pixi run -q python tools/llm_ranking.py --check  # exit 1 if it differs
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from emmykit.llm.catalogue import DEFAULT_HOSTS
from emmykit.llm.models_dev import parse_catalogue_file, validate_catalogue_file
from emmykit.llm.refresh import (
    BENCHMARKS_SNAPSHOT_PATH,
    EPOCH_SNAPSHOT_PATH,
    SNAPSHOT_PATH,
)
from emmykit.llm.scores import load_rule, score_rows
from emmykit.llm.scores_data import (
    ScoresData,
    parse_benchmarks_file,
    parse_epoch_index_file,
    validate_benchmarks_file,
    validate_epoch_index_file,
)

ROOT: Final = Path(__file__).resolve().parent.parent
FIXTURE_PATH: Path = ROOT / "tests" / "data" / "llm_ranking.json"
_PLACES: Final = 6


def _read(path: Path) -> dict[str, Any]:
    """Read a bundled JSON file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _rounded(value: float | None) -> float | None:
    """Round a skill for storing; unknown stays unknown."""
    return None if value is None else round(value, _PLACES)


def compute_ranking() -> list[dict[str, Any]]:
    """Score the current chat rows of the default hosts from the bundled files.

    Returns:
        One mapping per row with its name, both skills, both sources and the
        metric that gave the coding skill, sorted by name.

    Raises:
        OSError: A bundled file cannot be read.
        ValueError: A bundled file is not fit to be used.
    """
    catalogue_file = _read(SNAPSHOT_PATH)
    validate_catalogue_file(catalogue_file)
    epoch_file = _read(EPOCH_SNAPSHOT_PATH)
    validate_epoch_index_file(epoch_file)
    benchmarks_file = _read(BENCHMARKS_SNAPSHOT_PATH)
    validate_benchmarks_file(benchmarks_file)

    catalogue = parse_catalogue_file(catalogue_file, layer="snapshot")
    rows = [
        entry
        for entry in catalogue.entries.values()
        if entry.host in DEFAULT_HOSTS and entry.is_chat and not entry.is_deprecated
    ]
    data = ScoresData(
        epoch=parse_epoch_index_file(epoch_file, layer="snapshot"),
        benchmarks=parse_benchmarks_file(benchmarks_file, layer="snapshot"),
    )
    return [
        {
            "name": name,
            "general_skill": _rounded(scores.general.value),
            "general_source": scores.general.source,
            "code_skill": _rounded(scores.code.value),
            "code_source": scores.code.source,
            "code_metric": scores.code.metric,
        }
        for name, scores in sorted(score_rows(rows, data, load_rule()).items())
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Write the stored ranking, or check it.

    Args:
        argv: Command-line arguments. Defaults to those of the process.

    Returns:
        The exit status: 1 if ``--check`` finds that the file differs or is
        missing, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if the stored file differs",
    )
    args = parser.parse_args(argv)

    text = json.dumps(compute_ranking(), indent=1) + "\n"
    if args.check:
        if FIXTURE_PATH.is_file() and FIXTURE_PATH.read_text(encoding="utf-8") == text:
            return 0
        print(f"{FIXTURE_PATH} differs; run tools/llm_ranking.py", file=sys.stderr)
        return 1
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
