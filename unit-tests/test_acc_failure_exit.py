"""Failure signalling: a run that could not process its images must exit non-zero.

A caller (shell script, SLURM array, the GUI's job runner) only has the exit code to go
on. Three pairs through ``python -m pivtools_cli.cli`` for both pipelines:
  * control: clean pairs exit 0 and write output;
  * truncated TIFF: the B frame of pair 2 cut to half its bytes;
  * blank run: every frame all zeros, so every vector is invalid.

Both failures once exited 0 because ``main()`` caught and logged every error; these are
regression guards against that coming back. They check the exit code only; the message naming the
failed pair is tested beside the code that raises it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    cli_log_tail,
    record,
    run_cli,
    seed_for,
    template_config,
    write_uniform_pairs,
)

pytestmark = [pytest.mark.accuracy, pytest.mark.slow]

IMAGE_SHAPE = (256, 256)
NUM_PAIRS = 3
SHIFT_DX_DY = (2.3, -1.2)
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
MODES = list(OVERRIDES)


def _make(work: Path, mode: str, damage: str) -> None:
    write_uniform_pairs(
        work / "src", IMAGE_SHAPE, [SHIFT_DX_DY] * NUM_PAIRS, seed=seed_for(7)
    )
    if damage == "truncated_tiff":
        victim = work / "src" / "B00002_B.tif"
        data = victim.read_bytes()
        victim.write_bytes(data[: len(data) // 2])
    elif damage == "blank_run":
        for frame in sorted((work / "src").glob("B*.tif")):
            tifffile.imwrite(frame, np.zeros(IMAGE_SHAPE, np.uint16))
    elif damage != "none":
        raise ValueError(f"unknown damage {damage!r}")
    template_config(work, work / "src", NUM_PAIRS, OVERRIDES[mode])


def _run(tmp_path: Path, mode: str, damage: str):
    _make(tmp_path, mode, damage)
    run = run_cli(mode, tmp_path)
    outputs = sorted(p.name for p in (tmp_path / "base").rglob("*.mat"))
    log = (run.stdout + "\n" + run.stderr).splitlines()
    errors = [ln.split("] ", 1)[-1][:160] for ln in log if "ERROR" in ln][:4]
    record(
        f"exit_code[{mode},{damage}]",
        returncode=run.returncode,
        outputs=outputs,
        error_lines=errors,
        cli_seconds=run.seconds,
    )
    return run, outputs


@pytest.mark.parametrize("mode", MODES)
def test_clean_run_exits_zero(tmp_path, mode):
    """Control: the same data, untouched, exits 0 and writes output."""
    run, outputs = _run(tmp_path, mode, "none")
    assert run.returncode == 0, cli_log_tail(run)
    assert outputs, "a clean run wrote no output"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("damage", ["truncated_tiff", "blank_run"])
def test_failed_run_exits_nonzero(tmp_path, mode, damage):
    run, outputs = _run(tmp_path, mode, damage)
    assert run.returncode != 0, (
        f"{mode} exited 0 after {damage}; outputs written: {outputs}\n"
        + cli_log_tail(run, 15)
    )
