"""Every file a real run writes in its unit folder is one the path check measures.

The Windows path-length check (``run_manifest.refuse_overlong_output_paths``)
measures the names ``_planned_output_names`` lists. A writer that adds or renames
a file without updating that list would let a run past the check and fail it
mid-run, so this runs a small instantaneous and a small ensemble job through the
CLI, with every optional output on, and lists what they wrote.

A numbered series is planned by its last member only (the longest name), so a
written name is covered when a planned name has the same pattern with its digit
runs ignored and is at least as long.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from accuracy_fields import (
    cli_log_tail,
    find_output_dir,
    run_cli,
    seed_for,
    template_config,
    write_uniform_pairs,
)

from pivtools_core.config import Config
from pivtools_core.run_manifest import _planned_output_names

pytestmark = pytest.mark.slow

IMAGE_SHAPE = (256, 256)
NUM_PAIRS = 3
SHIFT_DX_DY = (2.5, -1.5)

# Every option that writes an extra file into the unit folder, on.
OPTIONAL_OUTPUTS = {
    "instantaneous": {
        "instantaneous_piv": {"dump_correlation_planes": True},
        "preprocessing": {"gain_normalisation": True},
        "processing": {"instantaneous": True, "ensemble": False},
    },
    "ensemble": {
        "ensemble_piv": {"save_diagnostics": True, "store_planes": True},
        "preprocessing": {"gain_normalisation": True},
        "processing": {"instantaneous": False, "ensemble": True},
    },
}


def _pattern(name: str) -> str:
    return re.sub(r"\d+", "#", name)


def _uncovered(written: list[str], planned: list[str]) -> list[str]:
    """Written names no planned name of the same pattern is at least as long as."""
    longest: dict[str, int] = {}
    for name in planned:
        key = _pattern(name)
        longest[key] = max(longest.get(key, 0), len(name))
    return [n for n in written if len(n) > longest.get(_pattern(n), -1)]


@pytest.mark.parametrize("mode", ["instantaneous", "ensemble"])
def test_every_file_a_run_writes_is_planned(tmp_path: Path, mode: str) -> None:
    work = tmp_path / mode
    write_uniform_pairs(
        work / "src", IMAGE_SHAPE, [SHIFT_DX_DY] * NUM_PAIRS, seed=seed_for(5)
    )
    cfg_path = template_config(work, work / "src", NUM_PAIRS, OPTIONAL_OUTPUTS[mode])

    run = run_cli(mode, work)
    assert run.returncode == 0, cli_log_tail(run)

    out = find_output_dir(work, mode)
    written = sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    )
    planned = _planned_output_names(Config(cfg_path), mode)
    assert written, f"the {mode} run wrote nothing in {out}"
    assert _uncovered(written, planned) == [], (written, planned)
