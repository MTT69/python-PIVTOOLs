"""The stepped calibration routes answer their own refusals in the app's body.

Every failure under ``/backend/`` is ``{"success": false, "error": <message>}``
(``pivtools_gui.errors``), whoever answers it, so the GUI reads one shape. Each case here
reaches one of a stepped route's own refusals and requires that body (with any field the
route adds beside it). The click save answers ``success``, as the flat click save does,
never a second flag of its own.

The routes run on the request-field sweep's stepped source (``backend``), which has no
saved sequence.
"""

# ruff: noqa: F811  (the imported ``backend`` pytest fixture is re-bound by each test's parameter)

from __future__ import annotations

from typing import Any, Dict, NamedTuple

import pytest
from test_calibration_request_field_sweep import (  # noqa: F401  (fixtures); noqa: E402  (sibling-test reuse)
    _STEPPED,
    N_VIEWS,
    backend,
    renders,
)


class Refusal(NamedTuple):
    verb: str
    rule: str
    request: Dict[str, Any]
    status: int


UNKNOWN_SEQUENCE = "no-such-sequence"
REFUSALS = {
    "detect: datum outside the window": Refusal(
        "POST",
        "/calibration/stepped/detect_sequence",
        {**_STEPPED, "start_frame_idx": 1, "datum_frame_idx": N_VIEWS + 1},
        400,
    ),
    "detect: window past the last frame": Refusal(
        "POST",
        "/calibration/stepped/detect_sequence",
        {**_STEPPED, "start_frame_idx": 1, "datum_frame_idx": 1, "num_frames": 99},
        400,
    ),
    "inputs save: stereo_config": Refusal(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "stereo_config": "transmission"},
        400,
    ),
    "inputs save: clicks in the replaced shape": Refusal(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "fiducials": {}},
        400,
    ),
    "inputs save: no saved poses": Refusal(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "detection_stamp": "s", "clicks": {}},
        200,
    ),
    "restore: camera pair not two cameras": Refusal(
        "GET",
        "/calibration/stepped/restore_sequence",
        {**_STEPPED, "method": "stereo", "camera_pair": "1,1,1"},
        400,
    ),
    "pose: no sequence id": Refusal(
        "GET",
        "/calibration/stepped/sequence_pose_detection",
        {"camera": 1, "frame_idx": 1},
        400,
    ),
    "pose: sequence not found": Refusal(
        "GET",
        "/calibration/stepped/sequence_pose_detection",
        {"sequence_id": UNKNOWN_SEQUENCE, "camera": 1, "frame_idx": 1},
        410,
    ),
    "snap: no sequence id": Refusal(
        "POST",
        "/calibration/stepped/snap_fiducial",
        {"camera": 1, "click_x": 1.0, "click_y": 2.0},
        400,
    ),
    "snap: sequence not found": Refusal(
        "POST",
        "/calibration/stepped/snap_fiducial",
        {
            "sequence_id": UNKNOWN_SEQUENCE,
            "camera": 1,
            "click_x": 1.0,
            "click_y": 2.0,
        },
        410,
    ),
    "generate: stereo_config": Refusal(
        "POST",
        "/calibration/stepped/generate_model",
        {**_STEPPED, "stereo_config": "transmission"},
        400,
    ),
    "generate: no saved sequence": Refusal(
        "POST",
        "/calibration/stepped/generate_model",
        {**_STEPPED, "dt": 1.0},
        410,
    ),
}


def _send(client, refusal: Refusal):
    if refusal.verb == "GET":
        return client.get(refusal.rule, query_string=refusal.request)
    return client.post(refusal.rule, json=refusal.request)


@pytest.mark.parametrize("name", list(REFUSALS))
def test_a_stepped_routes_own_refusal_is_the_apps_body(backend, name):
    refusal = REFUSALS[name]
    resp = _send(backend, refusal)
    body = resp.get_json()
    assert resp.status_code == refusal.status, body
    assert body["success"] is False, body
    assert isinstance(body["error"], str) and body["error"], body
    assert "saved" not in body, body
