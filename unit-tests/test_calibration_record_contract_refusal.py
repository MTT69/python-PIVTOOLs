"""A calibration record from an older coordinate contract is refused with one sentence.

Every record stamps the coordinate contract it was written under. A record with no
stamp, or an older one, was made by an older PIVTOOLs: loading it raises
``OutdatedRecordError`` with the same sentence as any other outdated record, asking for
a recalibration, which the routes show verbatim. A record stamped with a NEWER contract
than this build reads is not outdated: it says so and names both versions.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.io
from fixtures.stale import rewrite_mat
from test_charuco_record_opencv_stamp import (  # noqa: E402  (sibling-test reuse)
    KINDS,
    REFUSAL,
)

from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.pipeline import build_scale_factor_record


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_without_a_contract_stamp_is_outdated(kind, tmp_path):
    save, load = KINDS[kind]
    path = rewrite_mat(save(tmp_path, "dotboard"), drop="contract_version")
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL) as exc:
        load(path)
    assert path.name in str(exc.value)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_from_an_older_contract_is_outdated(kind, tmp_path, monkeypatch):
    save, load = KINDS[kind]
    path = save(tmp_path, "dotboard")
    monkeypatch.setattr(REC, "CONTRACT_VERSION", REC.CONTRACT_VERSION + 1)
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL):
        load(path)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_from_a_newer_contract_names_both_versions(
    kind, tmp_path, monkeypatch
):
    save, load = KINDS[kind]
    written = REC.CONTRACT_VERSION
    path = save(tmp_path, "dotboard")
    monkeypatch.setattr(REC, "CONTRACT_VERSION", written - 1)
    with pytest.raises(ValueError, match="newer PIVTOOLs") as exc:
        load(path)
    assert not isinstance(exc.value, REC.OutdatedRecordError)
    assert f"contract_version {written}" in str(exc.value)


# ---- A record in the contract-1 layout --------------------------------------------
#
# Contract 1 stored the world frame as a signed permutation of the grid axes
# (swap_axes, col_sign, row_sign, origin_grid) and the scale factor the same way. Such a
# record lacks the fields this build parses (rotation, origin_board_mm, x_dir, y_dir),
# so the contract must be read before anything else: a contract-1 file answers with the
# one recalibrate sentence, never a missing-field or attribute error.

_V1_WORLD_FRAME = {
    "mode": "clicks",
    "origin_px": np.array([10.0, 20.0]),
    "x_axis_px": np.array([110.0, 20.0]),
    "y_axis_px": np.array([10.0, 120.0]),
    "swap_axes": 0,
    "col_sign": 1,
    "row_sign": -1,
    "origin_grid": np.array([0.0, 8.0]),
    "origin_mm": np.array([0.0, 0.0]),
    "world_offset_mm": np.array([]),
}
_V1_SCALE_FACTOR = {
    "origin_px": np.array([[30.0, 40.0]]),
    "mm_per_pixel": 0.25,
    "swap_axes": 1,
    "col_sign": 1,
    "row_sign": -1,
}


def _save_scale_factor(model_dir, board_type):
    record = build_scale_factor_record(
        camera=1,
        origin_px=(30.0, 40.0),
        px_per_mm=4.0,
        dt=1e-4,
        x_dir="right",
        y_dir="up",
    )
    return REC.save_mono(record, model_dir)


V1_KINDS = {
    **{k: (save, load) for k, (save, load) in KINDS.items()},
    "scale_factor": (_save_scale_factor, REC.load_mono),
}


def _as_contract_1(path):
    replace = {"contract_version": 1, "world_frame": _V1_WORLD_FRAME}
    if "scale_factor_model" in scipy.io.loadmat(str(path)):
        replace["scale_factor_model"] = _V1_SCALE_FACTOR
    return rewrite_mat(path, replace=replace)


@pytest.mark.parametrize("kind", sorted(V1_KINDS))
def test_a_contract_1_record_is_refused_before_it_is_parsed(kind, tmp_path):
    save, load = V1_KINDS[kind]
    path = _as_contract_1(save(tmp_path, "dotboard"))
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL) as exc:
        load(path)
    assert path.name in str(exc.value)


def test_a_current_scale_factor_record_without_its_directions_names_the_field(
    tmp_path,
):
    path = rewrite_mat(
        _save_scale_factor(tmp_path, "scale_factor"),
        drop=("scale_factor_model", "y_dir"),
    )
    with pytest.raises(ValueError, match="scale_factor_model.y_dir"):
        REC.load_mono(path)
