"""A failed view in a synchronous detect is answered in the route's or the command's own error shape, naming the view.

``set_detection.detect_set`` wraps a view whose detection raised as ``ViewDetectionFailed`` ("camera 1 frame 2:
ValueError: ...") and a worker process that died as ``DetectionPoolBroken``; both are RuntimeErrors, so a route that
caught only the detector's ValueError would let them reach the app's handler as a 500. Every synchronous caller
names ``set_detection.DETECTION_FAULTS``: the mono and stereo generate and the joint overlay's Detect answer
``{success: false, error}`` (200), and the CLI's detect-charuco, detect-stereo and detect-joint exit with
``"<command>: <message>"``. The job routes (flat and stepped Detect, joint generate) fail their job with the message
and are not repeated here.

A view's failure goes through the real ``detect_set`` (one worker, so in this process) with the detector replaced
by one that raises on a chosen view; a dead worker is ``detect_set`` itself raising ``DetectionPoolBroken``.
"""

from __future__ import annotations

# ruff: noqa: F811  (the imported ``env`` and ``source`` pytest fixtures are re-bound by each test's parameter)
import pytest
from test_calibration_cli_parity import _detect_args, _stub_loading, source  # noqa: F401
from test_calibration_detect_joint_cli import _args as _joint_args
from test_calibration_detect_joint_cli import _FakeConfig as _JointCliConfig
from test_calibration_detect_joint_cli import (
    _install,
    _stop_at_the_solve,
    _write_settings,
)
from test_calibration_detect_views_routes import _FakeDetector, env  # noqa: F401
from test_calibration_generate_strict import _BackendClient, _gen, _joint_route

import pivtools_cli.calibration_cli as cli
import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration.detection import set_detection as SD

DETECTOR_FAULT = "could not convert string to float: 'a'"
WORKER_DIED = "a detection worker process stopped without an answer (killed)"
PLENTY_OF_MEMORY = 64 * 2**30  # bytes: never the cap here


def _in_process(monkeypatch) -> None:
    """One worker, so the real ``detect_set`` detects in this process and sees the replaced detector."""
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: 1)
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)


def _tagged_view_raises(monkeypatch, frame: int, camera: int) -> str:
    """The real ``detect_set``, its detector raising ValueError on the view tagged (``frame``, ``camera``) (the
    route suites' images carry their frame at pixel (0, 0) and camera at (0, 1)); others detect as the fake does.
    Returns the error the route must answer."""
    _in_process(monkeypatch)
    fake = _FakeDetector()

    def _detect(board, params, image):
        if (int(image[0, 0]), int(image[0, 1])) == (frame, camera):
            raise ValueError(DETECTOR_FAULT)
        return fake.detect(image)

    monkeypatch.setattr(SD, "_detect_view", _detect)
    monkeypatch.setattr(V, "detect_set", SD.detect_set)
    return f"camera {camera} frame {frame}: ValueError: {DETECTOR_FAULT}"


def _worker_dies(monkeypatch, module) -> str:
    """``module``'s ``detect_set`` stops the set as a dead worker does. Returns the error the caller must answer."""

    def _died(board, params, images, names, on_view=None):
        raise SD.DetectionPoolBroken(WORKER_DIED)

    monkeypatch.setattr(module, "detect_set", _died)
    return WORKER_DIED


FAULTS = ["a_view_raises", "a_worker_dies"]


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_a_generate_whose_detection_fails_answers_its_refusal_naming_the_view(
    env, monkeypatch, stereo, fault
):
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}
    error = (
        _tagged_view_raises(monkeypatch, frame=2, camera=1)
        if fault == "a_view_raises"
        else _worker_dies(monkeypatch, V)
    )

    r = _gen(_BackendClient(), **where)

    assert r.status_code == 200
    assert r.get_json() == {"success": False, "error": error}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_joint_detect_whose_detection_fails_answers_its_refusal_naming_the_view(
    tmp_path, monkeypatch, fault
):
    _client, body = _joint_route(tmp_path, monkeypatch)
    error = (
        _tagged_view_raises(monkeypatch, frame=2, camera=1)
        if fault == "a_view_raises"
        else _worker_dies(monkeypatch, V)
    )

    r = _BackendClient().post(
        "/calibration/joint/resolve_grid", json={**body, "refresh": True}
    )

    assert r.status_code == 200
    assert r.get_json() == {"success": False, "error": error}


def _every_view_raises(monkeypatch) -> str:
    """The real ``detect_set`` in the CLI, its detector raising on every view: the first, camera 1 frame 1, fails
    the set. Returns the message the command must exit with, less the command's name."""
    _in_process(monkeypatch)

    def _detect(board, params, image):
        raise ValueError(DETECTOR_FAULT)

    monkeypatch.setattr(SD, "_detect_view", _detect)
    monkeypatch.setattr(cli, "detect_set", SD.detect_set)
    return f"camera 1 frame 1: ValueError: {DETECTOR_FAULT}"


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("detect_mono_command", "detect-charuco"),
        ("detect_stereo_command", "detect-stereo"),
    ],
)
def test_a_cli_detect_whose_detection_fails_exits_naming_the_view(
    source, monkeypatch, command, name, fault
):
    _stub_loading(monkeypatch)
    error = (
        _every_view_raises(monkeypatch)
        if fault == "a_view_raises"
        else _worker_dies(monkeypatch, cli)
    )
    args = (
        _detect_args(camera=1) if command == "detect_mono_command" else _detect_args()
    )

    with pytest.raises(SystemExit) as stopped:
        getattr(cli, command)(args)

    assert str(stopped.value) == f"{name}: {error}"


@pytest.mark.parametrize("fault", FAULTS)
def test_detect_joint_whose_detection_fails_exits_naming_the_view(
    tmp_path, monkeypatch, fault
):
    _install(monkeypatch, _JointCliConfig())
    _write_settings(tmp_path)
    _stop_at_the_solve(monkeypatch, "charuco")
    error = (
        _every_view_raises(monkeypatch)
        if fault == "a_view_raises"
        else _worker_dies(monkeypatch, cli)
    )

    with pytest.raises(SystemExit) as stopped:
        cli.detect_joint_command(_joint_args(tmp_path, cameras="1,2"))

    assert str(stopped.value) == f"detect-joint: {error}"
