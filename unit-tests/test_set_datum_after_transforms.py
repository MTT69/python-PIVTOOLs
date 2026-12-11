"""POST /calibration/set_datum on a run the transforms have written.

A transform records on coordinates.mat the rules it followed and the list applied to
the coordinates the run was made with, and a viewer preview keeps a copy of the
coordinates from before it. The datum moves positions only, so every one of those
records must survive it: the command line reads the list to leave a transformed run
as it is, and the viewer reads the copy to clear a preview.

A datum while a preview is held is refused. The preview's coordinates are the copy
turned by the preview's map M, so a datum d clicked on them would have to move the
copy by M⁻¹·d (not d) for clearing and re-applying the preview to give the same
coordinates; that shift is not defined here, so the datum waits for the preview to
be applied to every frame or cleared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from fixtures.backend_app import backend_client
from test_transform_apply_to_all_after_clicks import (
    N_FRAMES,
    VECTOR_FORMAT,
    _cal_dir,
    _click,
    _workspace,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core.coordinate_utils import extract_coordinates
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    APPLIED_KEY,
    COORDINATES_FILENAME,
    TRANSFORM_RULES_KEY,
    load_mat_for_transform,
)
from pivtools_gui.transforms.transform_production import TransformProcessor

DATUM = (3.0, -2.0)


class _RouteConfig:
    """The config surface set_datum reads."""

    def __init__(self, base: Path):
        self.base_paths = [str(base)]
        self.num_frame_pairs = N_FRAMES


def _set_datum(base: Path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _RouteConfig(base))
    client = backend_client(V.calibration_bp)
    return client.post(
        "/calibration/set_datum",
        json={
            "base_path_idx": 0,
            "x": DATUM[0],
            "y": DATUM[1],
            "camera": 1,
            "merged": False,
            "is_uncalibrated": False,
            "type_name": "instantaneous",
            "is_stereo": False,
        },
    )


def _coords(base: Path):
    coords_file = _cal_dir(base, 1) / COORDINATES_FILENAME
    return extract_coordinates(load_mat_for_transform(coords_file)["coordinates"], 1)


def _ux_shape(base: Path, frame: int) -> tuple:
    mat = load_mat_for_transform(_cal_dir(base, 1) / (VECTOR_FORMAT % frame))
    return np.asarray(mat["piv_result"].ux).shape


def test_a_datum_keeps_the_transform_record_so_the_cli_leaves_the_run(
    tmp_path, monkeypatch
):
    """Transformed by the command line, then a datum, then the command line again
    with the same list: the run is found already transformed, its coordinates moved by
    the datum only and laid out as its vectors."""
    base = _workspace(tmp_path / "run", monkeypatch)
    ops = {1: ["rotate_90_cw"]}
    assert TransformProcessor(
        base_dir=base, camera_transforms=ops
    ).process_all_cameras()["success"]
    cx, cy = _coords(base)

    res = _set_datum(base, monkeypatch)
    assert res.status_code == 200, res.get_json()
    coords_file = _cal_dir(base, 1) / COORDINATES_FILENAME
    kept = scipy.io.loadmat(str(coords_file), squeeze_me=True)
    assert TRANSFORM_RULES_KEY in kept and kept[APPLIED_KEY] == "rotate_90_cw"

    again = TransformProcessor(base_dir=base, camera_transforms=ops).process_camera(1)

    assert again["success"], again
    assert again["already_transformed_files"] == N_FRAMES
    gx, gy = _coords(base)
    np.testing.assert_array_equal(gx, cx - DATUM[0])
    np.testing.assert_array_equal(gy, cy - DATUM[1])
    assert gx.shape == _ux_shape(base, 1)


def test_a_datum_while_a_preview_is_held_is_refused_and_clearing_restores(
    tmp_path, monkeypatch
):
    base = _workspace(tmp_path / "run", monkeypatch)
    original = _coords(base)
    _click(base, 1, 1, "rotate_90_cw")
    coords_file = _cal_dir(base, 1) / COORDINATES_FILENAME
    before = coords_file.read_bytes()

    res = _set_datum(base, monkeypatch)

    assert res.status_code == 400
    error = res.get_json()["error"]
    assert str(coords_file) in error and "preview" in error
    assert coords_file.read_bytes() == before

    cleared = VectorTransformProcessor(
        base_path=base, transformations=[], camera=1
    ).clear_transformations(frame=1, camera=1)
    assert cleared["success"], cleared
    for got, want in zip(_coords(base), original, strict=True):
        np.testing.assert_array_equal(got, want)
