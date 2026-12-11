"""The vector viewer's transform routes answer every failure by name.

A request they cannot use is refused naming the field (400). Every other error reaches
the app's JSON error handlers, mounted as the GUI server mounts them
(``fixtures.backend_app``): a config.yaml the schema refuses answers the CONFIG_REFUSED
body, and a fault answers 500 with its type and message, never a bare "Internal server
error". The transform processor is doubled: what fails is what the test makes fail.
"""

from __future__ import annotations

import pytest
from fixtures.backend_app import backend_client

import pivtools_gui.plotting.app.transform_views as TV
from pivtools_core.config import PairingStrideError
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.image_handling.readers.pivraw_reader import PivrawError
from pivtools_gui.errors import CONFIG_REFUSED, REFUSED_FILE_STATUS

FAULT = TypeError("a coding fault deep in the processor")

LOCATION = {
    "camera": 1,
    "merged": False,
    "is_uncalibrated": False,
    "type_name": "instantaneous",
    "is_stereo": False,
}

ROUTES = ("/transform_frame", "/clear_transform", "/transform_all_frames")


class _Processor:
    """A transform processor that raises ``error`` when it is made."""

    error: BaseException = FAULT

    def __init__(self, **_kwargs) -> None:
        raise self.error


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(TV, "get_config", lambda: object())
    monkeypatch.setattr(TV, "VectorTransformProcessor", _Processor)
    return backend_client(TV.transform_bp)


def _body(**overrides) -> dict:
    body = {"base_path": "/data", "frame": 1, "transformation": "flip_ud", **LOCATION}
    body.update(overrides)
    return {k: v for k, v in body.items() if v is not None}


@pytest.mark.parametrize("route", ROUTES)
def test_a_fault_reaches_the_app_and_answers_500_naming_it(client, route):
    res = client.post(route, json=_body())

    assert res.status_code == 500, res.get_data(as_text=True)
    assert res.get_json() == {"success": False, "error": f"TypeError: {FAULT}"}


@pytest.mark.parametrize("route", ROUTES)
def test_a_config_refused_inside_the_route_answers_the_refusal_body(
    client, monkeypatch, route
):
    refused = ConfigRefused([Issue("base_paths", "must be a list of folders")])
    monkeypatch.setattr(_Processor, "error", refused)

    res = client.post(route, json=_body())

    assert res.status_code == REFUSED_FILE_STATUS, res.get_data(as_text=True)
    body = res.get_json()
    assert body["status"] == CONFIG_REFUSED
    assert body["issues"][0]["path"] == "base_paths"


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("frame", ["two", 2.5, True, 0, None], ids=repr)
def test_a_frame_that_is_not_a_whole_number_from_1_is_refused_by_name(
    client, route, frame
):
    """Never read as another frame: 2.5 transformed frame 2, true frame 1, and a
    missing frame frame 1."""
    res = client.post(route, json=_body(frame=frame))

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert "'frame'" in error
    assert repr(frame) in error


@pytest.mark.parametrize(
    "error",
    [
        PivrawError("camera 1's .pivraw run cannot be paired by trigger"),
        PairingStrideError("images.pairing strides do not suit .cine"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_batch_on_a_recording_the_reader_refuses_answers_400_with_its_reason(
    client, monkeypatch, error
):
    monkeypatch.setattr(_Processor, "error", error)

    res = client.post("/transform_all_frames", json=_body())

    assert res.status_code == 400, res.get_data(as_text=True)
    assert res.get_json() == {"success": False, "error": str(error)}


class _BatchProcessor:
    """A processor whose source frame holds a pending flip and whose batch raises
    ``FAULT`` part-way."""

    def __init__(self, **_kwargs) -> None:
        pass

    def get_transform_status(self, frame, camera):
        return {"success": True, "pending_transformations": ["flip_ud"]}

    def transform_all_frames(self, **_kwargs):
        raise FAULT


class _InlineThread:
    """Runs the batch job in the request, so its recorded failure can be read back."""

    def __init__(self, target, **_kwargs) -> None:
        self._target = target
        self.daemon = True

    def start(self) -> None:
        self._target()


def test_a_batch_job_that_fails_records_the_error_type_and_message(client, monkeypatch):
    """As the routes answer a fault: "TypeError: ..." rather than the bare message."""
    monkeypatch.setattr(TV, "VectorTransformProcessor", _BatchProcessor)
    monkeypatch.setattr(TV.threading, "Thread", _InlineThread)

    res = client.post("/transform_all_frames", json=_body())

    assert res.status_code == 200, res.get_data(as_text=True)
    job = TV.job_manager.get_job(res.get_json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == f"TypeError: {FAULT}"
