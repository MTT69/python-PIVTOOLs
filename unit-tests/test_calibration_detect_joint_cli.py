"""The ``detect-joint`` CLI command: what it reads from the GUI's saved inputs and the settings, and its guard rails.

``detect_joint_command`` labels the rig's images from the joint ``inputs.mat`` (camera 1's datum clicks with the
frame they were made on, a typed origin, the pairings, the skipped images) and the settings' Datum view
(``rig.datum_frame``); no flag names the datum. Exercised without images: the image loader and the detector are
stubbed and the solve stopped where it is called, so each case checks what the command hands the shared driver or
the refusal it gives before reading an image. The labelling and the solve themselves are pinned by the driver's own
tests (``test_calibration_joint_driver``).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest
from fixtures import joint_views as J
from fixtures.calibration_boards import charuco_board, stepped_board

import pivtools_cli.calibration_cli as cli
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import boards
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.joint_driver import (
    DATUM_CLICKS_ON_ANOTHER_CAMERA,
    DATUM_CLICKS_ON_ANOTHER_IMAGE,
    JOINT_BOARD_RELEASE,
    JOINT_DISTORTION_MODEL,
    JOINT_FIX_ASPECT_RATIO,
)

# ---------------------------------------------------------------------------
# detect_joint_command
# ---------------------------------------------------------------------------


class _FakeConfig:
    """Minimal config double for detect-joint: the pointer block and the rig's cameras.

    Image sourcing and board geometry live in the source's settings sidecar (written by
    ``_write_settings``), the saved inputs in the joint ``inputs.mat``.
    """

    camera_count = 2

    def __init__(self, camera_numbers=(1, 2)):
        self.calibration = {"active": "planar"}
        self.camera_numbers = list(camera_numbers)


def _write_settings(src, fit=None, board=None, datum_frame=1):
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
            "rig": {"dt": 1.0, "datum_frame": datum_frame},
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
        board_release=None,
        force=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _install(monkeypatch, cfg):
    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    monkeypatch.setattr(cli, "_cfg2", lambda c: c.calibration)


def test_detect_joint_rejects_a_stepped_board(tmp_path, monkeypatch):
    """The settings board is a stepped one, which the CLI does not detect."""
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path, board=stepped_board())
    with pytest.raises(SystemExit, match="detects charuco and dotboard boards"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))


def test_detect_joint_requires_cameras(tmp_path, monkeypatch):
    """No cameras in the config and no ``--cameras``: the rig is undefined and the solve refuses."""
    _install(monkeypatch, _FakeConfig(camera_numbers=()))
    _write_settings(tmp_path)
    with pytest.raises(SystemExit, match="set the rig's cameras in the config"):
        cli.detect_joint_command(_args(tmp_path))


@pytest.mark.parametrize("flag", ["--datum-camera", "--datum-view"])
def test_no_flag_names_the_datum(flag):
    """The datum is camera 1's image at the settings' Datum view: a flag naming it is refused by the parser."""
    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    with pytest.raises(SystemExit):
        parser.parse_args(["detect-joint", flag, "1"])


def test_no_distortion_flag_on_detect_joint():
    """The joint solve's lens model is fixed (the GUI's), so no flag names one."""
    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    with pytest.raises(SystemExit):
        parser.parse_args(["detect-joint", "--distortion", "standard"])


def test_detect_joint_rejects_bad_board_release(tmp_path, monkeypatch):
    cfg = _FakeConfig()
    _install(monkeypatch, cfg)
    _write_settings(tmp_path)
    with pytest.raises(SystemExit, match="board_release must be"):
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", board_release="bogus"))


# ---------------------------------------------------------------------------
# What the GUI saved is what the CLI solves with
# ---------------------------------------------------------------------------

TYPED_ORIGIN = [12.5, -3.0]


class _Solved(Exception):
    """Stops the command at the solve, carrying the keywords it was handed."""


def _stop_at_the_solve(monkeypatch, board_type):
    """Images, detection and the detection persist stubbed; the solve records what it is handed."""
    loaded: list = []

    def _load_views(*args, **kwargs):
        loaded.append(kwargs.get("camera"))
        return [np.zeros((8, 8), np.uint8) for _ in range(3)]

    detected = DetectionResult(
        success=True,
        board_type=board_type,
        image_points=np.zeros((4, 2)),
        board_local_points=np.zeros((4, 3)),
    )
    monkeypatch.setattr(cli, "_load_views", _load_views)
    monkeypatch.setattr(
        cli,
        "detect_set",
        lambda board, params, images, names, on_view=None: [detected for _ in images],
    )
    monkeypatch.setattr(cli, "_persist_joint_detections", lambda *a, **k: None)

    def _solve(*args, **kwargs):
        raise _Solved(kwargs)

    monkeypatch.setattr(cli, "run_joint_from_inputs", _solve)
    return loaded


def _preset_settings(tmp_path, datum_frame=1):
    _write_settings(
        tmp_path,
        board=boards.preset_board("lavision-qr7-560-21.2"),
        datum_frame=datum_frame,
    )


def _click_record():
    """A click record of camera 1's image (origin, +X, +Y)."""
    image = J.rig(1, (1,))[(1, 1)]
    return J.labelled_record(J.labelled(image), image, (9, 10), (11, 10), (9, 7))


def _datum_clicks(frame):
    """Camera 1's datum click record as the GUI saves it, with the camera and frame it was
    clicked on."""
    return {**_click_record(), "camera": 1, "frame": frame}


def _save_joint(source, board_type, **inputs):
    INP.save_inputs(
        rec.joint_model_dir_for_source(source, board_type),
        path_type="joint",
        board_type=board_type,
        **inputs,
    )


def test_detect_joint_solves_with_the_stored_typed_origin(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeConfig())
    _write_settings(tmp_path)
    _save_joint(tmp_path, "charuco", origin_mm=TYPED_ORIGIN)
    _stop_at_the_solve(monkeypatch, "charuco")

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))

    assert solved.value.args[0]["inputs"].origin_mm == TYPED_ORIGIN


def test_detect_joint_solves_with_the_guis_lens_model_and_board_release_whatever_the_fit_block(
    tmp_path, monkeypatch
):
    """The joint generate in the GUI fits the one pinhole the joint solve models (standard
    distortion, fx == fy) and releases the whole board; the CLI applies the same, so a
    settings file whose single-camera fit asks for another lens still solves the rig, as
    in the GUI."""
    _install(monkeypatch, _FakeConfig())
    _write_settings(
        tmp_path, fit={"distortion_model": "rational", "fix_aspect_ratio": False}
    )
    _stop_at_the_solve(monkeypatch, "charuco")

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", model_type="pinhole"))

    handed = solved.value.args[0]
    assert handed["distortion_model"] == JOINT_DISTORTION_MODEL
    assert handed["fix_aspect_ratio"] is JOINT_FIX_ASPECT_RATIO
    assert handed["board_release"] == JOINT_BOARD_RELEASE


def test_detect_joint_solves_with_the_saved_datum_pairings_and_skips_on_the_config_cameras(
    tmp_path, monkeypatch
):
    pairing = J.pairing((1, 2), _click_record(), (2, 2), _click_record())
    _install(monkeypatch, _FakeConfig(camera_numbers=(1, 2)))
    _preset_settings(tmp_path, datum_frame=2)
    _save_joint(
        tmp_path,
        "dotboard",
        datum_clicks=_datum_clicks(2),
        pairings=[pairing],
        skipped=[[2, 3]],
    )
    loaded = _stop_at_the_solve(monkeypatch, "dotboard")

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path))

    handed = solved.value.args[0]
    assert handed["cameras"] == [1, 2] and loaded == [1, 2]
    assert handed["datum_frame"] == 2
    assert handed["inputs"].datum_clicks == _datum_clicks(2)
    assert handed["inputs"].pairings == [pairing]
    assert handed["inputs"].skipped == [[2, 3]]
    # The images the saved clicks are read on are kept from the detection pass.
    monkeypatch.setattr(CR, "detect_clicked", lambda image, board, request: image.shape)
    for camera, frame in ((1, 2), (2, 2)):
        assert handed["detect_clicked"](camera, frame, {}) == (8, 8)


def test_detect_joint_solves_with_the_saved_placements_and_keeps_their_images(
    tmp_path, monkeypatch
):
    clicks = _click_record()
    placement = J.placement((2, 3), clicks, [4, -1])
    _install(monkeypatch, _FakeConfig(camera_numbers=(1, 2)))
    _preset_settings(tmp_path)
    _save_joint(tmp_path, "dotboard", placements=[placement])
    _stop_at_the_solve(monkeypatch, "dotboard")

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path))

    handed = solved.value.args[0]
    assert handed["inputs"].placements == [placement]
    # The placed image is detected from its clicks, so it is kept from the detection pass.
    monkeypatch.setattr(CR, "detect_clicked", lambda image, board, request: image.shape)
    assert handed["detect_clicked"](2, 3, {}) == (8, 8)


def _detect_by_camera(monkeypatch, *outcomes):
    """Every view of the n-th camera detected gets ``outcomes[n]``, in the rig's camera order."""
    per_camera = iter(outcomes)

    def _detect_set(board, params, images, names, on_view=None):
        outcome = next(per_camera)
        return [outcome for _ in images]

    monkeypatch.setattr(cli, "detect_set", _detect_set)


@pytest.mark.parametrize(
    "outcomes",
    [
        # A custom board has no fiducials, so every image of every camera is labelled by clicks.
        (J.needs_clicks(), J.needs_clicks()),
        # A camera whose board shows no fiducials is labelled through ties to another camera.
        (J.labelled(J.rig(1, (1,))[(1, 1)]), J.needs_clicks()),
    ],
    ids=["custom_board", "camera_labelled_only_through_ties"],
)
def test_detect_joint_hands_a_camera_whose_images_need_clicks_to_the_solve(
    tmp_path, monkeypatch, outcomes
):
    _install(monkeypatch, _FakeConfig(camera_numbers=(1, 2)))
    _preset_settings(tmp_path)
    _stop_at_the_solve(monkeypatch, "dotboard")
    _detect_by_camera(monkeypatch, *outcomes)

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path))

    assert solved.value.args[0]["cameras"] == [1, 2]


def test_detect_joint_refuses_only_the_camera_that_detected_nothing(
    tmp_path, monkeypatch
):
    _install(monkeypatch, _FakeConfig(camera_numbers=(1, 2)))
    _preset_settings(tmp_path)
    _stop_at_the_solve(monkeypatch, "dotboard")
    _detect_by_camera(monkeypatch, J.needs_clicks(), J.refused())

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path))

    msg = str(refused.value)
    assert "no usable view of the calibration target — camera 2: view 1 refused" in msg
    assert "camera 1" not in msg


def _detect_by_view(monkeypatch, *views_by_camera):
    """The k-th view of the n-th camera detected gets ``views_by_camera[n][k]``."""
    per_camera = iter(views_by_camera)

    def _detect_set(board, params, images, names, on_view=None):
        views = iter(next(per_camera))
        return [next(views) for _ in images]

    monkeypatch.setattr(cli, "detect_set", _detect_set)


def test_detect_joint_names_untied_images_that_need_clicks_apart_from_unusable_ones(
    tmp_path, monkeypatch, capsys
):
    _install(monkeypatch, _FakeConfig(camera_numbers=(1, 2)))
    _preset_settings(tmp_path)
    tie = J.pairing((1, 1), _click_record(), (2, 1), _click_record())
    _save_joint(tmp_path, "dotboard", pairings=[tie], skipped=[[2, 4]])
    _stop_at_the_solve(monkeypatch, "dotboard")
    detected = J.labelled(J.rig(1, (1,))[(1, 1)])
    _detect_by_view(
        monkeypatch,
        [detected] * 4,
        # tied, untied, refused, skipped
        [J.needs_clicks(), J.needs_clicks(), J.refused(), J.needs_clicks()],
    )
    monkeypatch.setattr(
        cli,
        "_load_views",
        lambda *a, **k: [np.zeros((8, 8), np.uint8) for _ in range(4)],
    )

    with pytest.raises(_Solved):
        cli.detect_joint_command(_args(tmp_path))

    lines = capsys.readouterr().out.splitlines()
    unusable = [line for line in lines if "not usable" in line]
    untied = [line for line in lines if "no tie or placement" in line]
    assert len(unusable) == 1 and "camera 2 view 3 refused" in unusable[0]
    assert "view 2" not in unusable[0] and "view 1" not in unusable[0]
    assert len(untied) == 1 and "camera 2 view 2" in untied[0]
    assert "view 1" not in untied[0] and "view 4" not in untied[0]


def test_detect_joint_refuses_datum_clicks_made_on_another_image_before_detecting(
    tmp_path, monkeypatch
):
    _install(monkeypatch, _FakeConfig())
    _preset_settings(tmp_path, datum_frame=1)
    _save_joint(tmp_path, "dotboard", datum_clicks=_datum_clicks(2))
    loaded = _stop_at_the_solve(monkeypatch, "dotboard")

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path))

    assert str(
        refused.value
    ) == "detect-joint: " + DATUM_CLICKS_ON_ANOTHER_IMAGE.format(clicked=2, now=1)
    assert loaded == []


def test_detect_joint_refuses_datum_clicks_made_on_another_camera_before_detecting(
    tmp_path, monkeypatch
):
    """``--cameras 2`` makes camera 2's image the datum: camera 1's clicks are never read
    on it."""
    _install(monkeypatch, _FakeConfig())
    _preset_settings(tmp_path, datum_frame=1)
    _save_joint(tmp_path, "dotboard", datum_clicks=_datum_clicks(1))
    loaded = _stop_at_the_solve(monkeypatch, "dotboard")

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path, cameras="2"))

    assert str(
        refused.value
    ) == "detect-joint: " + DATUM_CLICKS_ON_ANOTHER_CAMERA.format(clicked=1, now=2)
    assert loaded == []


def test_detect_joint_refuses_a_typed_origin_beside_the_datum_clicks_before_detecting(
    tmp_path, monkeypatch
):
    """Only a hand-edited sidecar holds both; the command names it before any image."""
    _install(monkeypatch, _FakeConfig())
    _preset_settings(tmp_path)
    _save_joint(
        tmp_path, "dotboard", datum_clicks=_datum_clicks(1), origin_mm=TYPED_ORIGIN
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
    _save_joint(tmp_path, "charuco", origin_mm=TYPED_ORIGIN)
    _outdate(joint_dir)
    persist = cli._persist_joint_detections
    loaded = _stop_at_the_solve(monkeypatch, "charuco")
    monkeypatch.setattr(cli, "_persist_joint_detections", persist)
    sentence = INP.OUTDATED_JOINT_INPUTS.format(path=INP.inputs_path(joint_dir))

    with pytest.raises(SystemExit) as refused:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2"))
    assert (
        str(refused.value) == f"detect-joint: {sentence} (--force detects them again)"
    )
    assert loaded == []

    with pytest.raises(_Solved) as solved:
        cli.detect_joint_command(_args(tmp_path, cameras="1,2", force=True))

    assert solved.value.args[0]["inputs"].origin_mm is None
    why = f"{INP.inputs_path(joint_dir)} was made by an older PIVTOOLs"
    assert INP.STORED_CLICKS_NOT_USED.format(why=why) in capsys.readouterr().out
    side = INP.load_inputs(joint_dir)
    assert side.origin_mm is None and sorted(side.detections) == [1, 2]
