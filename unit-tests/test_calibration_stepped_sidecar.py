"""Stepped-board detection sidecar: persistence + reuse round-trip.

The stepped flow holds detections in a process-memory cache during a session; the
sidecar (``model/inputs.mat``) is the durable store that lets a model be regenerated
from disk — detections AND the operator's clicks — without re-detecting or re-clicking.
These tests pin the round-trip (every pose keeps its status, reason and labels) and the
det_key invalidation that gates reuse.
"""

import numpy as np

from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.app import stepped_views as sv
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import DotBoardParams
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.calibration.inputs_store import save_inputs, try_load_inputs

PRESET = "lavision-309-15-3"


def _params() -> DotBoardParams:
    return DotBoardParams(load_preset(PRESET))


def _labelled() -> DetectionResult:
    """A minimal labelled detection: two dots on the A lattice, one on each level."""
    return DetectionResult(
        success=True,
        board_type="stepped",
        image_points=np.array([[10.0, 20.0], [30.0, 40.0]]),
        board_local_points=np.array([[-150.0, 150.0, 0.0], [-135.0, 150.0, -3.0]]),
        grid_indices=np.array([[0, 0], [1, 0]]),
        spacing_mm=15.0,
        status=OK,
        lattice=np.array(["A", "A"]),
        level=np.array([0, 1]),
        anchored=True,
    )


def _needs_clicks() -> DetectionResult:
    return DetectionResult(
        success=False,
        board_type="stepped",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        grid_indices=np.empty((0, 2), int),
        status=NEEDS_CLICKS,
        reason="the fiducials were not found: click the origin, a dot along +x and a dot along +y",
        lattice=np.empty(0, "<U1"),
        level=np.empty(0, int),
        anchored=False,
    )


def _entry(params):
    return {
        "cameras": [1, 2],
        "frame_indices": [1, 2, 3],
        "datum_frame_idx": 1,
        "source_idx": 0,
        "params": params,
        "image_format": None,
        "image_type": None,
        "detections": {
            1: [_labelled(), _needs_clicks(), _labelled()],
            2: [
                _labelled(),
                _labelled(),
                sv._unread_det("the image could not be read: x"),
            ],
        },
        "images": {1: [None, None, None], 2: [None, None, None]},
        "image_size": {1: (640, 480), 2: (640, 480)},
    }


def test_sequence_sidecar_round_trip(tmp_path):
    params = _params()
    sv._save_sequence_sidecar(tmp_path, _entry(params))

    model_dir = rec.stereo_model_dir_for_source(tmp_path, 1, 2, "stepped")
    assert (model_dir / "inputs.mat").is_file()

    side = try_load_inputs(model_dir)
    assert side is not None

    # det_key is stable and recomputable from the same inputs (gates reuse).
    assert side.det_key == sv._stepped_det_key(
        [1, 2], [1, 2, 3], 1, None, None, params, zero_based=False
    )

    # Sequence descriptor persisted so a later session regenerates from the file alone.
    seq = side.coords["sequence"]
    assert seq["frame_indices"] == [1, 2, 3]
    assert seq["datum_frame_idx"] == 1
    assert side.board_params["dot_spacing_mm"] == params.dot_spacing_mm
    assert side.board_params["step_height_mm"] == params.board["step_mm"]

    # Every pose keeps its slot, status and reason; labelled poses keep their labels.
    entry = _entry(params)
    for cam in (1, 2):
        for got, want in zip(
            side.detections[cam], entry["detections"][cam], strict=True
        ):
            assert (got.status, got.reason) == (want.status, want.reason)
            np.testing.assert_allclose(got.image_points, want.image_points)
            np.testing.assert_allclose(got.board_local_points, want.board_local_points)
    first = side.detections[1][0]
    assert first.lattice.tolist() == ["A", "A"] and first.level.tolist() == [0, 1]
    assert side.detections[2][2].status == REFUSED


def test_det_key_invalidates_on_frame_change():
    params = _params()

    def key(frames, datum, zero_based=False):
        return sv._stepped_det_key(
            [1, 2], frames, datum, None, None, params, zero_based=zero_based
        )

    base = key([1, 2, 3], 1)
    assert base != key([1, 2, 4], 1)
    assert base != key([1, 2, 3], 2)
    # Flipping 0/1 indexing reads different files for the same frame numbers.
    assert base != key([1, 2, 3], 1, zero_based=True)


def test_det_key_invalidates_on_a_board_change():
    other = load_preset(PRESET)
    other["step_mm"] = 4.0
    key = [
        sv._stepped_det_key([1], [1, 2], 1, None, None, p, zero_based=False)
        for p in (_params(), DotBoardParams(other))
    ]
    assert key[0] != key[1]


def test_clicks_merge_with_the_sequence(tmp_path):
    """The clicks block persists and merges with the sequence descriptor (no clobber)."""
    sv._save_sequence_sidecar(tmp_path, _entry(_params()))
    model_dir = rec.stereo_model_dir_for_source(tmp_path, 1, 2, "stepped")

    clicks = {
        1: ({"origin": [1.0, 2.0], "x_axis": [3.0, 2.0], "y_axis": [1.0, 4.0]}, "peak"),
        2: (
            {"origin": [5.0, 6.0], "x_axis": [7.0, 6.0], "y_axis": [5.0, 8.0]},
            "trough",
        ),
    }
    coords = dict(try_load_inputs(model_dir).coords)
    coords.update(sv._clicks_to_coords(clicks))
    save_inputs(model_dir, path_type="stepped", board_type="stepped", coords=coords)

    side = try_load_inputs(model_dir)
    assert side.coords["sequence"]["frame_indices"] == [1, 2, 3]
    assert side.coords["cameras"] == {
        "1": {
            "fiducials": {
                "origin": [1.0, 2.0],
                "x_axis": [3.0, 2.0],
                "y_axis": [1.0, 4.0],
            },
            "clicked_level": "peak",
        },
        "2": {
            "fiducials": {
                "origin": [5.0, 6.0],
                "x_axis": [7.0, 6.0],
                "y_axis": [5.0, 8.0],
            },
            "clicked_level": "trough",
        },
    }
