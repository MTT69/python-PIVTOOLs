"""The shared multi-camera driver: the saved inputs labelled, solved and saved with a row per image.

``joint_driver.run_joint_from_inputs`` is what the GUI's generate and the CLI's detect-joint both run, so its contract
is pinned here once: the images that need clicks are detected from the clicks that label them, the labelling is
refused whole when any saved input is refused (nothing is solved or saved), datum clicks made on another image than
the Datum view are refused by name, and every saved record carries the per-image rows the results table shows.

Synthetic rigs (``fixtures.joint_views``): exact projections of the QR7 preset, so a solve reprojects to the floor.
Detection from clicks is the truth stand-in ``joint_views.detect_clicked``, patched into ``click_records``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from fixtures import joint_views as J

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration import joint_driver as JD
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.joint_driver import (
    CAMERA_NOT_PLACED,
    DATUM_CLICKS_ON_ANOTHER_CAMERA,
    DATUM_CLICKS_ON_ANOTHER_IMAGE,
    LABELS_REFUSED,
    POLYNOMIAL_DATUM_UNLABELLED,
    JointInputs,
    clicked_detector,
    image_rows,
    label_joint_images,
    run_joint_from_inputs,
    view_outcome_text,
)

# The dots each pairing clicks in both images.
PAIR_DOTS = ((10, 11), (12, 11), (10, 8))
# A rig solved on exact projections reprojects to well under this (px).
EXACT_RMS_PX = 0.05
CAMERAS = (1, 2)
N_FRAMES = 3


@pytest.fixture
def truth_clicks(monkeypatch):
    monkeypatch.setattr(CR, "detect_clicked", J.detect_clicked)


def _rig_with_one_image_needing_clicks():
    """Two cameras at three board positions, each labelled by its fiducials but camera 2 at position 3, which needs
    clicks; the pairing ties it to camera 1 there."""
    imgs = J.rig(N_FRAMES, CAMERAS)
    dets = {
        c: [J.labelled(imgs[(c, f)]) for f in range(1, N_FRAMES + 1)] for c in CAMERAS
    }
    dets[2][2] = J.needs_clicks()
    clicks_2 = CR.clicked_record(
        J.request(imgs[(2, 3)], *PAIR_DOTS), J.clicked(imgs[(2, 3)], *PAIR_DOTS)[0]
    )
    clicks_1 = J.labelled_record(dets[1][2], imgs[(1, 3)], *PAIR_DOTS)
    inputs = JointInputs(pairings=[J.pairing((1, 3), clicks_1, (2, 3), clicks_2)])
    return imgs, dets, inputs


def _detector(imgs):
    return clicked_detector(lambda c, f: imgs[(c, f)], J.PARAMS)


def _run(tmp_path, imgs, dets, inputs, model_type="pinhole", datum_frame=1, **kw):
    return run_joint_from_inputs(
        dets,
        {c: J.IMAGE_SIZE for c in dets},
        inputs=inputs,
        datum_frame=datum_frame,
        detect_clicked=clicked_detector(
            lambda camera, frame: imgs[(camera, frame)], J.PARAMS
        ),
        source=tmp_path,
        board="dotboard",
        model_type=model_type,
        spacing_mm=J.PITCH_MM,
        dt=1.0,
        cameras=sorted(dets),
        n_views=len(dets[1]),
        board_params=J.PARAMS,
        **kw,
    )


def test_an_image_tied_by_its_pairing_is_solved_and_every_image_has_a_row(
    tmp_path, truth_clicks
):
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()

    result = _run(tmp_path, imgs, dets, inputs)

    by_key = {(r["camera"], r["frame"]): r for r in result.images}
    assert sorted(by_key) == [(c, f) for c in CAMERAS for f in range(1, N_FRAMES + 1)]
    tied = by_key[(2, 3)]
    assert (tied["labelled_by"], tied["partner"], tied["moved_board"]) == (
        GG.LABELLED_BY_PAIRING,
        [1, 3],
        False,
    )
    assert tied["n"] == len(imgs[(2, 3)].ij)
    assert all(r["rms_px"] < EXACT_RMS_PX for r in result.images), [
        r["rms_px"] for r in result.images
    ]
    assert result.excluded_views == []


def _rig_with_cameras_labelled_only_through_camera_2(tie_camera_3: bool = True):
    """Three cameras at three board positions. Only camera 2 sees the fiducials; every image
    of cameras 1 and 3 needs clicks and is tied to camera 2 at its position (camera 3's only
    when ``tie_camera_3``). Camera 1 at position 1 is the datum."""
    cameras = (1, 2, 3)
    imgs = J.rig(N_FRAMES, cameras)
    dets = {
        c: [
            J.labelled(imgs[(c, f)]) if c == 2 else J.needs_clicks()
            for f in range(1, N_FRAMES + 1)
        ]
        for c in cameras
    }
    tied = (1, 3) if tie_camera_3 else (1,)
    pairings = []
    for c in tied:
        for f in range(1, N_FRAMES + 1):
            clicks = CR.clicked_record(
                J.request(imgs[(c, f)], *PAIR_DOTS),
                J.clicked(imgs[(c, f)], *PAIR_DOTS)[0],
            )
            partner = J.labelled_record(dets[2][f - 1], imgs[(2, f)], *PAIR_DOTS)
            pairings.append(J.pairing((2, f), partner, (c, f), clicks))
    return imgs, dets, JointInputs(pairings=pairings)


def test_a_camera_whose_every_image_is_tied_to_another_camera_is_solved(
    tmp_path, truth_clicks
):
    """No image of cameras 1 and 3 is labelled by the detector: each is labelled by its tie
    to camera 2, and the rig solves."""
    imgs, dets, inputs = _rig_with_cameras_labelled_only_through_camera_2()

    result = _run(tmp_path, imgs, dets, inputs)

    rows = {(r["camera"], r["frame"]): r for r in result.images}
    assert {
        k for k, r in rows.items() if r["labelled_by"] == GG.LABELLED_BY_PAIRING
    } == {(c, f) for c in (1, 3) for f in range(1, N_FRAMES + 1)}
    assert result.excluded_views == []
    assert all(r["rms_px"] < EXACT_RMS_PX for r in result.images), [
        r["rms_px"] for r in result.images
    ]


def test_a_camera_with_no_image_placed_is_refused_by_name_and_nothing_is_saved(
    tmp_path, truth_clicks
):
    """Camera 3's images all need clicks and none is tied: the solve is refused, naming
    camera 3 and what it needs."""
    imgs, dets, inputs = _rig_with_cameras_labelled_only_through_camera_2(
        tie_camera_3=False
    )

    with pytest.raises(ValueError) as refusal:
        _run(tmp_path, imgs, dets, inputs)

    assert str(refusal.value) == CAMERA_NOT_PLACED.format(
        camera=3, outcomes=view_outcome_text(dets[3])
    )
    assert not rec.joint_model_dir_for_source(tmp_path, "dotboard").exists()


def test_the_saved_joint_record_carries_the_rows(tmp_path, truth_clicks):
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()

    result = _run(tmp_path, imgs, dets, inputs)

    stored = rec.load_joint(result.paths[0])
    assert rec.parse_image_rows(stored.board_meta, result.paths[0]) == result.images


@pytest.mark.parametrize("units", ["px", "mm"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_row_whose_solve_residual_is_not_a_number_is_refused_naming_the_image(
    units, value
):
    images = [
        GG.ImageLabel(1, 1, "ok", GG.LABELLED_BY_FIDUCIALS, None, False, 40, ""),
        GG.ImageLabel(2, 3, "ok", GG.LABELLED_BY_FIDUCIALS, None, False, 40, ""),
    ]

    with pytest.raises(ValueError) as refusal:
        image_rows(images, {(1, 0): 0.1, (2, 2): value}, units)

    assert str(refusal.value) == rec.IMAGE_ROW_RESIDUAL_NOT_FINITE.format(
        camera=2, frame=3, value=value, units=units
    )


def test_each_polynomial_record_carries_its_cameras_rows(tmp_path, truth_clicks):
    """The polynomial fits each camera on its datum image only: that image has the in-plane fit residual (mm), the
    others no residual."""
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()

    result = _run(tmp_path, imgs, dets, inputs, model_type="polynomial")

    for camera, path in zip(result.cameras, result.paths, strict=True):
        rows = rec.parse_image_rows(rec.load_mono(path).board_meta, path)
        assert [(r["camera"], r["frame"]) for r in rows] == [
            (camera, f) for f in range(1, N_FRAMES + 1)
        ]
        assert rows[0]["rms_mm"] == result.per_camera_rms[camera]
        assert all(r["rms_mm"] is None for r in rows[1:])
        assert all(r["rms_px"] is None for r in rows)


def test_a_polynomial_camera_whose_datum_image_is_unlabelled_is_refused_naming_the_image(
    tmp_path, truth_clicks, monkeypatch
):
    """The polynomial fits each camera on its own datum image. Camera 2's image 3 needs
    clicks and is not paired, so with image 3 as the Datum view camera 2 has nothing to
    fit on: the run is refused naming the image counted from 1, before the solve."""
    imgs, dets, _ = _rig_with_one_image_needing_clicks()

    def _never(*_args, **_kwargs):
        raise AssertionError("the polynomial solve ran")

    monkeypatch.setattr(JD, "run_joint_polynomial", _never)
    with pytest.raises(ValueError) as refusal:
        _run(
            tmp_path,
            imgs,
            dets,
            JointInputs(),
            model_type="polynomial",
            datum_frame=3,
        )

    assert str(refusal.value) == POLYNOMIAL_DATUM_UNLABELLED.format(camera=2, frame=3)
    assert str(refusal.value).startswith("camera 2 image 3, the datum image, ")
    assert not rec.mono_model_dir_for_source(tmp_path, 1, "dotboard").exists()


def test_a_refused_labelling_solves_and_saves_nothing(tmp_path, truth_clicks):
    """A pairing of two images neither of which is labelled cannot tie them: the saved inputs are refused whole,
    never solved without the pairing the user saved."""
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()
    dets[1][2] = J.needs_clicks()
    clicks_1 = CR.clicked_record(
        J.request(imgs[(1, 3)], *PAIR_DOTS), J.clicked(imgs[(1, 3)], *PAIR_DOTS)[0]
    )
    inputs.pairings[0]["a"]["clicks"] = clicks_1

    with pytest.raises(ValueError) as info:
        _run(tmp_path, imgs, dets, inputs)

    neither = GG.NEITHER_LABELLED.format(
        first="camera 1 image 3", second="camera 2 image 3"
    )
    assert str(info.value) == LABELS_REFUSED.format(errors=neither)
    assert not rec.joint_model_dir_for_source(tmp_path, "dotboard").exists()


def _datum_clicks(imgs, dets, frame, camera=1):
    record = J.labelled_record(
        dets[camera][frame - 1], imgs[(camera, frame)], (9, 10), (11, 10), (9, 7)
    )
    return {**record, "camera": camera, "frame": frame}


def test_datum_clicks_made_on_another_camera_are_not_applied_and_lead_the_errors(
    truth_clicks,
):
    """A run on cameras 2 and 3 has camera 2's image as its datum: camera 1's clicks are
    never read on it."""
    cameras = (1, 2, 3)
    imgs = J.rig(N_FRAMES, cameras)
    dets = {
        c: [J.labelled(imgs[(c, f)]) for f in range(1, N_FRAMES + 1)] for c in cameras
    }
    inputs = JointInputs(datum_clicks=_datum_clicks(imgs, dets, 1, camera=1))
    run = {c: dets[c] for c in (2, 3)}

    grid = label_joint_images(run, J.PARAMS, _detector(imgs), 1, inputs)

    assert grid.errors == [DATUM_CLICKS_ON_ANOTHER_CAMERA.format(clicked=1, now=2)]
    assert grid.frame.mode == "fiducials"


def test_datum_clicks_made_on_another_image_are_not_applied_and_lead_the_errors(
    truth_clicks,
):
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()
    inputs = dataclasses.replace(inputs, datum_clicks=_datum_clicks(imgs, dets, 2))

    grid = label_joint_images(dets, J.PARAMS, _detector(imgs), 1, inputs)

    assert grid.errors == [DATUM_CLICKS_ON_ANOTHER_IMAGE.format(clicked=2, now=1)]
    assert grid.frame.mode == "fiducials"


def test_datum_clicks_made_on_the_datum_view_set_the_frame(truth_clicks):
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()
    inputs = dataclasses.replace(inputs, datum_clicks=_datum_clicks(imgs, dets, 2))

    grid = label_joint_images(dets, J.PARAMS, _detector(imgs), 2, inputs)

    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    np.testing.assert_array_equal(
        grid.index[(1, 1)], J.truth_index(imgs[(1, 2)], (9, 10))
    )


def test_a_solve_with_datum_clicks_made_on_another_image_is_refused_by_name(
    tmp_path, truth_clicks
):
    imgs, dets, inputs = _rig_with_one_image_needing_clicks()
    inputs = dataclasses.replace(inputs, datum_clicks=_datum_clicks(imgs, dets, 2))

    with pytest.raises(ValueError) as info:
        _run(tmp_path, imgs, dets, inputs, datum_frame=3)

    assert str(info.value) == LABELS_REFUSED.format(
        errors=DATUM_CLICKS_ON_ANOTHER_IMAGE.format(clicked=2, now=3)
    )


def _as_charuco(det):
    ij = np.asarray(det.grid_indices)
    return dataclasses.replace(
        det,
        board_type="charuco",
        point_ids=(ij[:, 1] * 21 + ij[:, 0]).astype(np.int64),
        lattice=None,
        level=None,
        anchored_by=None,
    )


@pytest.mark.parametrize("model_type", ["pinhole", "polynomial"])
def test_the_driver_reports_each_solved_views_rms(tmp_path, model_type):
    imgs = J.rig(4, cameras=(1, 2, 3))
    params = CharucoParams(22, 16, J.PITCH_MM / 1000.0)
    dets = {
        c: [_as_charuco(J.labelled(imgs[(c, f)])) for f in range(1, 5)]
        for c in (1, 2, 3)
    }

    driven = run_joint_from_inputs(
        dets,
        {c: J.IMAGE_SIZE for c in (1, 2, 3)},
        inputs=JointInputs(),
        datum_frame=1,
        detect_clicked=clicked_detector(
            lambda camera, frame: imgs[(camera, frame)], J.PARAMS
        ),
        source=tmp_path,
        board="charuco",
        model_type=model_type,
        spacing_mm=J.PITCH_MM,
        dt=1.0,
        cameras=[1, 2, 3],
        n_views=4,
        board_params=params,
    )

    if model_type == "pinhole":
        assert driven.view_rms == driven.pose_diversity.view_rms_px
        assert set(driven.view_rms) == {(c, v) for c in (1, 2, 3) for v in range(4)}
    else:
        # The polynomial fits each camera on its datum image only: that image's in-plane fit residual, mm.
        assert set(driven.view_rms) == {(1, 0), (2, 0), (3, 0)}
        for c in (1, 2, 3):
            assert driven.view_rms[(c, 0)] == driven.per_camera_rms[c]


def test_joint_inputs_of_no_sidecar_are_empty_and_of_a_sidecar_are_its_own(tmp_path):
    from pivtools_gui.calibration.inputs_store import load_inputs, save_inputs

    assert JointInputs.of(None) == JointInputs()
    save_inputs(
        tmp_path,
        path_type="joint",
        board_type="dotboard",
        origin_mm=[1.0, 2.0],
        skipped=[[2, 3]],
    )
    assert JointInputs.of(load_inputs(tmp_path)) == JointInputs(
        origin_mm=[1.0, 2.0], skipped=[[2, 3]]
    )
