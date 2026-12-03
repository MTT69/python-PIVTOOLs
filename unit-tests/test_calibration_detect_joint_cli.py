"""S1·Phase 4 — the ``detect-joint`` CLI command + the global_grid config reader.

Exercised: ``_global_grid_spec_from_cfg`` (the headless reader that turns the
``global_grid`` block into a ``GlobalGridSpec``) and ``detect_joint_command``'s
image-free guard rails (a board the CLI does not detect, missing cameras, the
pinhole model-fidelity checks), and the origin it solves with: the typed one the GUI
stored, refused beside the datum's clicks before any image is read.
The image-driven end-to-end solves were deleted 2026-07-29 — they depended on a
``stereo_charuco`` synthetic set that was never generated (see git history to
recover them if it ever is); the dotboard click path is covered at the resolver
level in ``test_calibration_global_grid``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fixtures.calibration_boards import charuco_board, dot_board, stepped_board

import pivtools_cli.calibration_cli as cli
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.base import DetectionResult

# ---------------------------------------------------------------------------
# _global_grid_spec_from_cfg — config block -> GlobalGridSpec
# ---------------------------------------------------------------------------


def test_spec_from_cfg_parses_datum_and_cross_camera_anchor():
    gg = {
        "datum_camera": 1,
        "datum_view": 0,
        "datum_clicks": {
            "origin": [10.0, 20.0],
            "x_axis": [110.0, 20.0],
            "y_axis": [10.0, 120.0],
            "origin_mm": [5.0, -3.0],
        },
        "anchors": [
            {
                "camera": 2,
                "view": 0,
                "correspondences": [
                    {
                        "pixel": [50.0, 60.0],
                        "same_as": [1, 0],
                        "ref_pixel": [200.0, 210.0],
                    },
                    {
                        "pixel": [80.0, 60.0],
                        "same_as": [1, 0],
                        "ref_pixel": [240.0, 210.0],
                    },
                ],
            },
        ],
    }
    spec = cli._global_grid_spec_from_cfg(gg)
    assert spec.datum_camera == 1 and spec.datum_view == 0
    np.testing.assert_allclose(spec.datum_clicks["origin"], [10.0, 20.0])
    np.testing.assert_allclose(spec.datum_clicks["origin_mm"], [5.0, -3.0])
    assert len(spec.anchors) == 1
    a = spec.anchors[0]
    assert (a.camera, a.view) == (2, 0)
    assert len(a.correspondences) == 2
    # same_as must be coerced from a YAML list to a (camera, view) tuple.
    assert a.correspondences[0].same_as == (1, 0)
    assert isinstance(a.correspondences[0].same_as, tuple)
    np.testing.assert_allclose(a.correspondences[0].ref_pixel, [200.0, 210.0])


def test_spec_from_cfg_handles_origin_literal_and_no_ref_pixel():
    gg = {
        "datum_camera": 1,
        "datum_view": 0,
        "datum_clicks": {
            "origin": [0.0, 0.0],
            "x_axis": [1.0, 0.0],
            "y_axis": [0.0, 1.0],
            "origin_mm": None,
        },
        "anchors": [
            {
                "camera": 1,
                "view": 1,
                "correspondences": [
                    {"pixel": [5.0, 6.0], "same_as": "origin"},
                ],
            },
        ],
    }
    spec = cli._global_grid_spec_from_cfg(gg)
    # A null origin_mm is the world origin on the origin dot.
    np.testing.assert_allclose(spec.datum_clicks["origin_mm"], [0.0, 0.0])
    corr = spec.anchors[0].correspondences[0]
    assert corr.same_as == "origin"
    assert corr.ref_pixel is None


def test_spec_from_cfg_raises_on_missing_datum_click():
    gg = {
        "datum_camera": 1,
        "datum_view": 0,
        "datum_clicks": {"origin": None, "x_axis": [1.0, 0.0], "y_axis": [0.0, 1.0]},
    }
    with pytest.raises(SystemExit, match="datum_clicks.origin"):
        cli._global_grid_spec_from_cfg(gg)


def test_spec_from_cfg_refuses_datum_clicks_without_origin_mm():
    """An absent origin_mm is not read as (0, 0)."""
    gg = {
        "datum_camera": 1,
        "datum_view": 0,
        "datum_clicks": {
            "origin": [0.0, 0.0],
            "x_axis": [1.0, 0.0],
            "y_axis": [0.0, 1.0],
        },
    }
    with pytest.raises(SystemExit, match="datum_clicks.origin_mm is missing"):
        cli._global_grid_spec_from_cfg(gg)


# ---------------------------------------------------------------------------
# detect_joint_command — end-to-end on the two-camera ChArUco set
# ---------------------------------------------------------------------------


class _FakeConfig:
    """Minimal config double for detect-joint: the pointer block + rig camera count.

    Image sourcing + board geometry now live in the SOURCE's settings sidecar
    (written by ``_write_settings``); the clicked-coords block lives in the
    sidecar ``inputs.mat``. ChArUco needs no clicks (corner ids give the grid)
    and its cameras come from ``--cameras`` here.
    """

    camera_count = 2

    def __init__(self):
        self.calibration = {"active": "planar"}


def _write_settings(src, fit=None, board=None):
    """The settings sidecar the command reads: a ChArUco board unless ``board``."""
    cs.save_settings(
        src,
        {
            "image": {
                "image_format": "calib%05d.png",
                "image_type": "standard",
                "n_views": 10,
                "use_camera_subfolders": True,
                "camera_subfolders": ["cam1", "cam2"],
            },
            "rig": {"dt": 1.0},
            "fit": fit or {},
            "board": board
            or charuco_board(squares_h=10, squares_v=7, square_size=0.030),
            "methods": {"charuco": {"min_corners": 6}},
        },
    )


def _args(source, **overrides):
    base = dict(
        source=str(source),
        cameras=None,
        image_format=None,
        n_views=None,
        model_type=None,
        distortion=None,
        board_release=None,
        force=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _install(monkeypatch, cfg):
    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    monkeypatch.setattr(cli, "_cfg2", lambda c: c.calibration)


# The e2e solves (charuco end-to-end, polynomial per-camera, cameras override,
# drop-failed-view, blank-camera-fatal) were deleted 2026-07-29: they skipif'd on
# a ``stereo_charuco`` synthetic set that was never generated on any machine, so
# they had never run anywhere. If that fixture set is ever rendered, recover them
# from git history — the guard tests below run without images and stay.


def test_detect_joint_rejects_a_stepped_board(tmp_path, monkeypatch):
    """The settings board is a stepped one, which the CLI does not detect."""
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path, board=stepped_board())
    with pytest.raises(SystemExit, match="detects charuco and dotboard boards"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))


def test_detect_joint_requires_cameras(tmp_path, monkeypatch):
    """No sidecar coords and no ``--cameras`` -> the rig is undefined and the solve refuses."""
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path)
    with pytest.raises(SystemExit, match="set the rig cameras"):
        cli.detect_joint_command(_args(tmp_path))


# The model-fidelity guards (these fire before any image is loaded, so no source is needed).


def test_detect_joint_rejects_non_standard_distortion(tmp_path, monkeypatch):
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path, fit={"distortion_model": "rational"})
    with pytest.raises(SystemExit, match="DaVis pinhole only"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", model_type="pinhole"))


def test_detect_joint_requires_fixed_aspect(tmp_path, monkeypatch):
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path, fit={"fix_aspect_ratio": False})
    with pytest.raises(SystemExit, match="fix_aspect_ratio"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", model_type="pinhole"))


def test_detect_joint_rejects_bad_board_release(tmp_path, monkeypatch):
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path)
    with pytest.raises(SystemExit, match="board_release must be"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", board_release="bogus"))


# ---------------------------------------------------------------------------
# The joint origin the GUI stored is the one the CLI solves with
# ---------------------------------------------------------------------------

TYPED_ORIGIN = [12.5, -3.0]


class _Solved(Exception):
    """Stops the command at the solve, carrying what it was handed."""


def _stop_at_the_solve(monkeypatch, board_type):
    """Images, detection and the detection persist stubbed; the solve records its origin."""
    loaded: list = []

    def _load_views(*args, **kwargs):
        loaded.append(kwargs.get("camera"))
        return [np.zeros((8, 8), np.uint8)]

    detected = DetectionResult(
        success=True,
        board_type=board_type,
        image_points=np.zeros((4, 2)),
        board_local_points=np.zeros((4, 3)),
    )
    monkeypatch.setattr(cli, "_load_views", _load_views)
    monkeypatch.setattr(
        cli,
        "_build_detector",
        lambda board, params: SimpleNamespace(detect=lambda img: detected),
    )
    monkeypatch.setattr(cli, "_persist_joint_detections", lambda *a, **k: None)

    def _solve(*args, **kwargs):
        raise _Solved(kwargs["origin_mm"])

    monkeypatch.setattr(cli, "run_joint_from_spec", _solve)
    return loaded


def test_detect_joint_solves_with_the_stored_typed_origin(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeConfig())
    _write_settings(tmp_path)
    INP.save_joint_inputs(
        rec.joint_model_dir_for_source(tmp_path, "charuco"),
        board_type="charuco",
        origin_mm=TYPED_ORIGIN,
    )
    _stop_at_the_solve(monkeypatch, "charuco")

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))

    assert solved.value.args[0] == tuple(TYPED_ORIGIN)


def test_detect_joint_refuses_a_typed_origin_beside_the_datum_clicks_before_detecting(
    tmp_path, monkeypatch
):
    """Only a hand-edited sidecar holds both; the command names it before any image."""
    _install(monkeypatch, _FakeConfig())
    _write_settings(tmp_path, board=dot_board(pitch_mm=10.0))
    INP.save_inputs(
        rec.joint_model_dir_for_source(tmp_path, "dotboard"),
        path_type="joint",
        board_type="dotboard",
        coords={
            "cameras": [1, 2],
            "datum_clicks": {
                "origin": [10.0, 40.0],
                "x_axis": [14.0, 40.0],
                "y_axis": [10.0, 36.0],
                "origin_mm": [0.0, 0.0],
            },
        },
        origin_mm=TYPED_ORIGIN,
    )
    loaded = _stop_at_the_solve(monkeypatch, "dotboard")

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path))

    assert str(refused.value) == f"detect-joint: {CR.TYPED_ORIGIN_BESIDE_CLICKS}"
    assert loaded == []


def _outdate(model_dir) -> None:
    """Rewrite the sidecar as an older PIVTOOLs wrote it (inputs schema 1)."""
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = 1
    savemat(str(path), mat, oned_as="row")


def test_detect_joint_force_replaces_an_outdated_sidecar(tmp_path, monkeypatch, capsys):
    """``--force`` is a fresh detection: the old file's stored inputs are not used (the
    console says why) and the run's write replaces it. Without it the run is refused,
    naming the flag, before any image is read."""
    _install(monkeypatch, _FakeConfig())
    _write_settings(tmp_path)
    joint_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    INP.save_joint_inputs(joint_dir, board_type="charuco", origin_mm=TYPED_ORIGIN)
    _outdate(joint_dir)
    persist = cli._persist_joint_detections
    loaded = _stop_at_the_solve(monkeypatch, "charuco")
    monkeypatch.setattr(cli, "_persist_joint_detections", persist)
    sentence = INP.OUTDATED_INPUTS.format(path=INP.inputs_path(joint_dir))

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))
    assert (
        str(refused.value) == f"detect-joint: {sentence} (--force detects them again)"
    )
    assert loaded == []

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", force=True))

    assert solved.value.args[0] == INP.joint_origin_mm(None)  # none saved: (0, 0)
    why = f"{INP.inputs_path(joint_dir)} was made by an older PIVTOOLs"
    assert INP.STORED_CLICKS_NOT_USED.format(why=why) in capsys.readouterr().out
    side = INP.load_inputs(joint_dir)
    assert side.origin_mm is None and sorted(side.detections) == [1, 2]
