"""The flat-board calibration routes send each view's fiducials and what labelled it.

The calibration overlay draws the fiducials that labelled each view, so the user sees they were read, and says so on
the picture when a view's were not. The routes send, per view, ``fiducials`` (``[{kind, x, y, level}]``, the pixels in
the convention of the view's ``image_points``; empty when no fiducial labelled it; null for a ChArUco board, which has
none) and ``anchored_by``; ``lattice`` and ``level`` beside the dots. ``detect_views`` and ``restore_detections`` give
the same answer, and a sidecar written before the fiducials were stored is refused with a sentence asking to detect
again. The stepped routes' payload is tested in ``test_calibration_stepped_routes``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

# ruff: noqa: F811  (the imported ``env`` pytest fixture is re-bound by every test's parameter)
from test_calibration_detect_views_routes import (  # noqa: E402  (sibling-test reuse, as elsewhere)
    FMT,
    N_VIEWS,
    _FakeDetector,
    _post_views,
    _tilt,
    env,  # noqa: F401  (pytest fixture)
)
from test_calibration_restore_detections_route import _backend_client, _restore
from test_calibration_sidecar_resolve import _detection

import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, Fiducial

NEEDS_CLICKS_FRAME = 2


def _ring_labelled(tilt: float) -> DetectionResult:
    """A view labelled by two rings, found on its first and seventh dots."""
    det = _detection(tilt)[0]
    a, b = det.image_points[0], det.image_points[6]
    return dataclasses.replace(
        det,
        anchored_by="rings",
        fiducials=(
            Fiducial("opencircle", float(a[0]), float(a[1]), 0),
            Fiducial("opencircle", float(b[0]), float(b[1]), 0),
        ),
    )


class _RingDetector(_FakeDetector):
    """As the suite's fake detector, every view labelled by its rings, except frame 2, which needs clicks."""

    def detect(self, img):
        frame, camera = int(img[0, 0]), int(img[0, 1])
        if frame == NEEDS_CLICKS_FRAME:
            return DetectionResult(
                success=False,
                board_type="dotboard",
                image_points=np.empty((0, 2)),
                board_local_points=np.empty((0, 3)),
                status=NEEDS_CLICKS,
                reason="fiducials not found: click the origin",
            )
        return _ring_labelled(_tilt(frame, camera))


@pytest.fixture
def ring_env(env, monkeypatch):
    client, base, params = env
    detector = _RingDetector()
    monkeypatch.setattr(
        V,
        "_detect_parallel",
        lambda board, p, imgs, spacing_mm=None, on_done=None: [
            detector.detect(i) for i in imgs
        ],
    )
    return client, base, params


def _expected(det: DetectionResult) -> list:
    return [
        {"kind": f.kind, "x": f.x, "y": f.y, "level": f.level} for f in det.fiducials
    ]


def test_detect_views_sends_each_views_fiducials_and_what_labelled_it(ring_env):
    client, _base, _params = ring_env
    frames = _post_views(client, camera=1)["by_camera"]["1"]["frames"]
    for frame in range(1, N_VIEWS + 1):
        view = frames[str(frame)]
        if frame == NEEDS_CLICKS_FRAME:
            assert view["status"] == NEEDS_CLICKS
            assert view["fiducials"] == [] and view["anchored_by"] is None
            continue
        want = _ring_labelled(_tilt(frame, 1))
        assert view["anchored_by"] == "rings"
        assert view["fiducials"] == _expected(want)
        assert view["lattice"] == want.lattice.tolist()
        assert view["level"] == want.level.tolist()
        # the fiducials are in the pixels the dots are sent in
        np.testing.assert_allclose(
            [view["fiducials"][0]["x"], view["fiducials"][0]["y"]],
            view["image_points"][0],
        )


def test_restore_sends_the_fiducials_detect_views_sent(ring_env):
    client, _base, _params = ring_env
    drawn = _post_views(client, camera=1)
    restored = _restore(client, camera=1)
    assert restored["fresh"] is True
    assert restored["by_camera"] == drawn["by_camera"]
    assert restored["by_camera"]["1"]["frames"]["1"]["fiducials"] != []


def test_a_sidecar_from_before_the_fiducials_were_stored_asks_to_detect_again(
    ring_env,
):
    """Restore fires on every tab open: an older sidecar is answered with its sentence, not a server error."""
    detecting, base, _params = ring_env
    _post_views(detecting, camera=1)
    client = _backend_client()  # with the app's error handlers: a refusal is not a 500
    path = INP.inputs_path(rec.mono_model_dir_for_source(base, 1, "dotboard"))
    from scipy.io import loadmat, savemat

    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = INP.SCHEMA_VERSION - 1
    savemat(str(path), mat, oned_as="row")

    r = client.post(
        "/backend/calibration/restore_detections",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "camera": 1,
        },
    )
    assert r.status_code == 200
    assert r.get_json() == {
        "exists": False,
        "error": (
            f"{path} was made by an older PIVTOOLs, please recalibrate by detecting "
            "the views again, which replaces it"
        ),
    }


def test_a_charuco_view_says_it_has_no_fiducials_rather_than_none_read():
    det = DetectionResult(
        success=True,
        board_type="charuco",
        image_points=np.array([[1.0, 2.0], [3.0, 4.0]]),
        board_local_points=np.zeros((2, 3)),
        grid_indices=np.array([[0, 0], [1, 0]]),
        point_ids=np.array([0, 1]),
    )
    payload = V._view_payload(det)
    assert payload["fiducials"] is None
    assert payload["anchored_by"] is None
