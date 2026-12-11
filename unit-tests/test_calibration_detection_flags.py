"""Per-view detection outcomes in the calibration record.

``pipeline.view_diagnostics_summary`` gives each view's usability, point count and
``[status, reason]``; it is persisted in ``board_meta["view_diagnostics"]`` and survives
the .mat round-trip (including the nested cam1/cam2 layout the stereo record uses, and a
single view, which ``squeeze_me`` would otherwise collapse). A record without the
outcomes is from an older PIVTOOLs and is refused when read.
"""

import numpy as np
import pytest

from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.camera_model import CameraModel, DistortionModel
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.pipeline import (
    OUTCOMES_FIELD,
    view_diagnostics_summary,
    view_outcomes,
)

CLICK_REASON = (
    "fiducials not found: click the origin, a dot along +x and a dot along +y"
)
NO_BOARD = "no lattice of marks was found"


def _detection(status="ok", reason="", n=12) -> DetectionResult:
    ok = status == "ok"
    n = n if ok else 0
    return DetectionResult(
        success=ok,
        board_type="dotboard",
        image_points=np.random.default_rng(0).uniform(0, 100, (n, 2)),
        board_local_points=np.zeros((n, 3)),
        status=status,
        reason=reason,
    )


def test_the_summary_gives_each_views_status_reason_and_point_count():
    s = view_diagnostics_summary(
        [
            _detection(),
            _detection("needs_clicks", CLICK_REASON),
            _detection("refused", NO_BOARD),
        ]
    )
    np.testing.assert_array_equal(s["view_index"], [0, 1, 2])
    np.testing.assert_array_equal(s["success"], [1, 0, 0])
    np.testing.assert_array_equal(s["n_points"], [12, 0, 0])
    assert view_outcomes(s) == [
        ("ok", ""),
        ("needs_clicks", CLICK_REASON),
        ("refused", NO_BOARD),
    ]


def _pinhole() -> CameraModel:
    K = np.array([[1000.0, 0, 512], [0, 1000.0, 512], [0, 0, 1]])
    return CameraModel(
        K=K,
        dist=np.zeros(5),
        R=np.eye(3),
        t=np.zeros((3, 1)),
        image_size=(1024, 1024),
        distortion_model=DistortionModel.STANDARD,
        rms=0.1,
    )


def _mono_record(vd) -> rec.MonoRecord:
    return rec.MonoRecord(
        world_frame=rec.WorldFrame(mode="image"),
        camera=1,
        board_type="dotboard",
        camera_model=_pinhole(),
        per_view_rms=[0.1, 0.2],
        board_meta={"spacing_mm": 15.0, "view_diagnostics": vd},
    )


def test_mono_record_view_outcomes_roundtrip(tmp_path):
    vd = view_diagnostics_summary(
        [_detection(), _detection("refused", NO_BOARD), _detection()]
    )
    rec.save_mono(_mono_record(vd), tmp_path)
    got = rec.load_mono(tmp_path).board_meta["view_diagnostics"]
    np.testing.assert_array_equal(got["n_points"], vd["n_points"])
    assert view_outcomes(got) == [("ok", ""), ("refused", NO_BOARD), ("ok", "")]


def test_stereo_record_nested_single_view_outcomes_roundtrip(tmp_path):
    vd1 = view_diagnostics_summary([_detection()])
    vd2 = view_diagnostics_summary([_detection("needs_clicks", CLICK_REASON)])
    record = rec.StereoRecord(
        world_frame=rec.WorldFrame(mode="image"),
        cam1=1,
        cam2=2,
        board_type="dotboard",
        model1=_pinhole(),
        model2=_pinhole(),
        R_stereo=np.eye(3),
        T_stereo=np.array([[100.0], [0], [0]]),
        per_view_rms1=[0.1],
        per_view_rms2=[0.2],
        board_meta={"spacing_mm": 15.0, "view_diagnostics": {"cam1": vd1, "cam2": vd2}},
    )
    rec.save_stereo(record, tmp_path)
    got = rec.load_stereo(tmp_path).board_meta["view_diagnostics"]
    assert view_outcomes(got["cam1"]) == [("ok", "")]
    assert view_outcomes(got["cam2"]) == [("needs_clicks", CLICK_REASON)]


def test_a_record_without_view_outcomes_is_from_an_older_pivtools(tmp_path):
    vd = view_diagnostics_summary([_detection()])
    del vd[OUTCOMES_FIELD]
    rec.save_mono(_mono_record(vd), tmp_path)
    got = rec.load_mono(tmp_path).board_meta["view_diagnostics"]
    with pytest.raises(ValueError, match="older PIVTOOLs, please recalibrate"):
        view_outcomes(got)
