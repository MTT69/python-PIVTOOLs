"""A model the user just made loads, and a solve the user's views defeat is a sentence.

Drives the real Flask handlers over the synthetic rigs of the generate suite:

- A joint (global grid) solve stamps the view its world frame was set on into every
  record it writes, so the model summary of each camera loads it (polynomial records)
  and the joint summary names the same view (pinhole record).
"""

from __future__ import annotations

# ruff: noqa: F811  (the imported ``env`` pytest fixture is re-bound by every test's parameter)
from test_calibration_generate_strict import _joint_model, _joint_route, _wait_joint

from pivtools_gui.calibration import record as rec

# The joint datum the tests solve on: 0-based in the joint request, as the joint wizard
# numbers views; the GUI numbers frames from 1.
JOINT_DATUM_VIEW = 1
JOINT_DATUM_FRAME = JOINT_DATUM_VIEW + 1
JOINT_DATUM_CAMERA = 1


def _joint_generate(client, body: dict) -> None:
    resp = client.post("/calibration/joint/generate", json=body).get_json()
    assert resp["success"] is True, resp
    status = _wait_joint(client, resp["job_id"])
    assert status["status"] == "completed", status


def test_each_camera_of_a_polynomial_joint_model_loads_in_the_model_summary(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    body.update(model_type="polynomial", datum_view=JOINT_DATUM_VIEW)
    _joint_generate(client, body)

    for cam in body["cameras"]:
        model = client.get(
            "/calibration/model",
            query_string={
                "source_path_idx": 0,
                "method": "planar",
                "camera": cam,
                "model_type": "polynomial",
            },
        ).get_json()
        assert model["exists"] is True, model
        assert model["world_frame"]["datum_frame"] == JOINT_DATUM_FRAME
        assert model["world_frame"]["datum_camera"] == JOINT_DATUM_CAMERA


def test_a_pinhole_joint_record_names_its_datum_view_once(tmp_path, monkeypatch):
    """The geometry block's datum view is the request's datum, numbered from 1, and the
    joint summary answers it."""
    client, body = _joint_route(tmp_path, monkeypatch)
    body.update(datum_view=JOINT_DATUM_VIEW)
    _joint_generate(client, body)

    path = rec.resolve_joint_path(
        rec.joint_model_dir_for_source(tmp_path, "charuco"), "pinhole"
    )
    record = rec.load_joint(path)
    assert rec.datum_view(record.board_meta, path) == (
        JOINT_DATUM_FRAME,
        JOINT_DATUM_CAMERA,
    )
    model = _joint_model(client)
    assert model["exists"] is True, model
    assert model["geometry"]["datum_frame"] == JOINT_DATUM_FRAME
    assert model["geometry"]["datum_camera"] == JOINT_DATUM_CAMERA
