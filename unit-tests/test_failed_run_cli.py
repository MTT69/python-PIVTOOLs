"""One blank pair among good ones fails the whole run, through the real CLI.

``python -m pivtools_cli.cli <mode>`` on three pairs whose pair 2 has a constant
(all-zero) frame A. Before the constant-frame refusal an ensemble run summed the
blank pair's empty correlation, counted it, exited 0 and wrote a complete-looking
``ensemble_result.mat``; an instantaneous run exited non-zero but named only the
pair's slot inside its batch. Each run must exit non-zero and
name the pair as numbered in the run together with the file to look at. An
ensemble run must also write no result: no ``ensemble_result.mat`` and no
vector file (instantaneous may already have saved the pairs before the blank
one). Its ``coordinates.mat`` may be there: a run writes the window grid before
the first pass, from the config and the image shape alone, so a folder a reader
opens mid-run or after a failure holds the grid; the run manifest still marks
the run unfinished.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    cli_log_tail,
    run_cli,
    seed_for,
    template_config,
    write_uniform_pairs,
)

pytestmark = pytest.mark.slow

IMAGE_SHAPE = (128, 128)
NUM_PAIRS = 3
BLANK_PAIR = 2
SHIFT_DX_DY = (2.3, -1.2)
# The one file a failed ensemble run may leave: the window grid, written before
# the first pass so a folder opened mid-run or after a failure holds it.
GRID_WRITTEN_FIRST = "coordinates.mat"
OVERRIDES = {
    "instantaneous": {
        "instantaneous_piv": {
            "window_size": [[64, 64], [32, 32]],
            "overlap": [50, 50],
            "runs": [2],
        },
        "batches": {"size": 1},
    },
    "ensemble": {
        "ensemble_piv": {
            "window_size": [[64, 64], [32, 32]],
            "overlap": [50, 50],
            "type": ["std", "std"],
            "runs": [1, 2],
        },
        "processing": {"instantaneous": False, "ensemble": True},
        "batches": {"size": 1},
    },
}


@pytest.mark.parametrize("mode", list(OVERRIDES))
def test_one_blank_pair_fails_the_run_naming_pair_and_file(tmp_path: Path, mode):
    source = tmp_path / "src"
    write_uniform_pairs(source, IMAGE_SHAPE, [SHIFT_DX_DY] * NUM_PAIRS, seed_for(11))
    victim = source / f"B{BLANK_PAIR:05d}_A.tif"
    tifffile.imwrite(victim, np.zeros(IMAGE_SHAPE, np.uint16))
    template_config(tmp_path, source, NUM_PAIRS, OVERRIDES[mode])

    run = run_cli(mode, tmp_path)
    text = run.stdout + "\n" + run.stderr

    assert run.returncode != 0, cli_log_tail(run)
    assert f"pair {BLANK_PAIR} of camera 1: frame A ({victim}) is constant" in text, (
        cli_log_tail(run)
    )
    if mode == "ensemble":
        # Ensemble writes one result for the whole run; none may exist. The
        # window grid is written before the first pass, so it may.
        written = sorted(
            p.name
            for p in (tmp_path / "base").rglob("*.mat")
            if p.name != GRID_WRITTEN_FIRST
        )
        assert written == [], f"a failed ensemble run wrote {written}"
