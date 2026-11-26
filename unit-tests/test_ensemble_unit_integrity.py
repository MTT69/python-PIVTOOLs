"""An ensemble unit's saved result is never half-written, and is complete before 'complete'.

The intermediate ``ensemble_result.mat`` written after each pass holds the passes a
resume loads, so a process killed mid-save must leave the previous file whole. And
an ensemble unit is marked complete only when every pass is recorded as saved and
the result and coordinates files exist.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pivtools_cli.piv.save_results as save_results


@pytest.fixture
def tiny_struct(monkeypatch):
    """Stand in for the ensemble struct builder: the save path is what is tested."""
    monkeypatch.setattr(
        save_results,
        "_create_ensemble_struct_all_passes",
        lambda result, runs, gradient_correction, image_height: np.arange(3.0),
    )
    return SimpleNamespace(passes=[object()])


def test_a_save_replaces_the_result_and_leaves_no_partial_file(tmp_path, tiny_struct):
    (tmp_path / "ensemble_result.mat").write_bytes(b"previous")
    save_results.save_ensemble_result_distributed(tiny_struct, tmp_path)
    loaded = scipy.io.loadmat(tmp_path / "ensemble_result.mat")
    assert np.array_equal(loaded["ensemble_result"].ravel(), np.arange(3.0))
    assert [p.name for p in tmp_path.iterdir()] == ["ensemble_result.mat"]


def test_a_save_that_dies_midway_leaves_the_previous_result_whole(
    tmp_path, tiny_struct, monkeypatch
):
    (tmp_path / "ensemble_result.mat").write_bytes(b"previous passes")

    def dies_midway(path, *args, **kwargs):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(save_results.scipy.io, "savemat", dies_midway)
    with pytest.raises(OSError, match="disk full"):
        save_results.save_ensemble_result_distributed(tiny_struct, tmp_path)
    assert (tmp_path / "ensemble_result.mat").read_bytes() == b"previous passes"
    assert [p.name for p in tmp_path.iterdir()] == ["ensemble_result.mat"]


# ---------------------------------------------------------------- completeness


@pytest.fixture
def ensemble_unit(tmp_path, monkeypatch):
    """ensemble's module config replaced by a two-pass rig; a running unit folder."""
    import importlib

    from test_failed_runs_fail import _make_config

    from pivtools_core.run_manifest import code_version, plan_run_units, start_unit

    cfg = _make_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("pivtools_core.ensemble")
    monkeypatch.setattr(module, "config", cfg)
    unit = plan_run_units(cfg, "ensemble")[0]
    start_unit(
        unit,
        "run",
        mode="ensemble",
        n_pairs=cfg.num_frame_pairs,
        config_snapshot="c.yaml",
        run_id="t",
        resume_from_pass=0,
        version=code_version(),
    )
    return module, unit.output_path, cfg.ensemble_num_passes


def test_an_ensemble_unit_with_every_pass_and_file_is_complete(ensemble_unit):
    from pivtools_core.run_manifest import record_pass_saved

    module, out, passes = ensemble_unit
    record_pass_saved(out, passes)
    for name in ("ensemble_result.mat", "coordinates.mat"):
        (out / name).write_bytes(b"x")
    module._require_complete_ensemble(out)


def test_an_ensemble_unit_short_of_a_pass_or_a_file_is_not_complete(ensemble_unit):
    from pivtools_core.run_manifest import record_pass_saved

    module, out, passes = ensemble_unit
    record_pass_saved(out, passes - 1)
    (out / "ensemble_result.mat").write_bytes(b"x")
    with pytest.raises(RuntimeError) as excinfo:
        module._require_complete_ensemble(out)
    message = str(excinfo.value)
    assert f"{passes - 1} of {passes} passes saved" in message
    assert "coordinates.mat missing" in message
