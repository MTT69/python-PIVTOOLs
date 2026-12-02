"""Every PIV pass carries its window size, and an ensemble file without it is refused.

The gradient correction of the ensemble Reynolds stresses subtracts the window
averaging term (L^2/12), so it needs each pass's window size. It used to be
optional: a pass without it was saved with uncorrected stresses after a log
warning. It is now a required field of both pass results, written for every pass
of an ensemble file (passes left out of ``runs`` included, so a resume can load
them), and the loader refuses a file that lacks it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_save_results_float32 import _ensemble_result, _save_ensemble

from pivtools_cli.piv.piv_result import PIVEnsemblePassResult, PIVPassResult
from pivtools_cli.piv.save_results import (
    load_ensemble_result,
    save_ensemble_result_distributed,
)

WINDOW = (16, 16)  # the window size _ensemble_result gives every pass


@pytest.mark.parametrize("cls", [PIVPassResult, PIVEnsemblePassResult])
def test_a_pass_result_cannot_be_built_without_its_window_size(cls):
    with pytest.raises(TypeError, match="window_size"):
        cls(ux_mat=np.zeros((2, 2), np.float32))


def test_a_pass_left_out_of_runs_still_records_its_window_size(tmp_path):
    result = _ensemble_result(n_passes=3)
    path = Path(
        save_ensemble_result_distributed(
            result, tmp_path, runs_to_save=[2], gradient_correction=True
        )
    )
    loaded, n = load_ensemble_result(path)
    assert n == 3
    assert loaded.passes[0].ux_mat is None
    assert [p.window_size for p in loaded.passes] == [WINDOW] * 3


def _drop_window_size(src: Path, dst: Path, pass_idx: int) -> None:
    """The file with one pass's ``window_size`` saved empty."""
    er = scipy.io.loadmat(str(src))["ensemble_result"].reshape(-1)
    er["window_size"][pass_idx] = np.empty((0, 0), dtype=np.float32)
    scipy.io.savemat(str(dst), {"ensemble_result": er}, oned_as="row")


@pytest.mark.parametrize("pass_idx", [0, 2])
def test_a_file_without_a_window_size_is_refused(tmp_path, pass_idx):
    path = _save_ensemble(_ensemble_result(n_passes=3), tmp_path, True)
    stale = tmp_path / "stale_ensemble_result.mat"
    _drop_window_size(path, stale, pass_idx)
    with pytest.raises(ValueError, match=rf"pass {pass_idx + 1} holds no window_size"):
        load_ensemble_result(stale)
