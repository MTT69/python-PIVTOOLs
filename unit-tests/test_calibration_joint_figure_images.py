"""A joint generate job says which camera's image figures it skipped, and why.

The joint solve's proof figures load each camera's views again for the detection overlays
and the dewarp. A camera whose images cannot be read (``OSError`` from the disk, or a
``ValueError`` from the reader, a settings value it needs among them) has its image figures
skipped: the calibration is unaffected, and the completed job's ``figures_skipped`` names
the camera and the reason, ``{"<camera>": "<Type>: <message>"}``, so the GUI can say so.
Any other error is a fault of the code, raised out of the image loader, never recorded as
an unreadable image.

A figure folder that cannot be written (an ``OSError``, here a file where the folder goes)
leaves the calibration saved and the job completed, with ``figures_unwritten`` giving
``"<Type>: <message>"`` (null when the figures were written). Any other error from the
figure writers is a fault of the code and fails the job by name.

The job runs on the real joint routes over the synthetic ChArUco rig (``_joint_route``);
the figure writer is a stand-in that loads each camera's datum image through the job's
image loader and records what the loader raised.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pytest
from test_calibration_generate_strict import (  # noqa: E402  (sibling-test reuse)
    _joint_route,
    _wait_joint,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core.calibration_settings import CalibrationSettingsError
from pivtools_gui.calibration import figures as FIG
from pivtools_gui.calibration import record as rec

UNREADABLE_CAMERA = 2
UNREADABLE = {
    "disk": PermissionError(13, "Permission denied"),
    "reader": ValueError("frame 1 of camera 2 is truncated"),
    "settings value": CalibrationSettingsError(
        "the source's settings.yaml names no image format"
    ),
}


def _figures_loading_each_datum(
    monkeypatch, fault: Optional[BaseException] = None
) -> Dict[int, List[str]]:
    """The joint figure writer replaced by one that loads each camera's datum image,
    camera :data:`UNREADABLE_CAMERA`'s views raising ``fault`` from then on (the
    detection before it reads them as they are); returns what the loader raised, by
    camera."""
    raised: Dict[int, List[str]] = {}
    load_views = V._load_views

    def unreadable(cam, *args, **kwargs):
        if int(cam) == UNREADABLE_CAMERA:
            raise fault
        return load_views(cam, *args, **kwargs)

    def write_joint_figures(figure_dir, *, result, datum_view, image_loader, **kw):
        if fault is not None:
            monkeypatch.setattr(V, "_load_views", unreadable)
        for cam in result.cameras:
            try:
                image_loader(cam, datum_view)
            except Exception as exc:
                raised.setdefault(int(cam), []).append(type(exc).__name__)
                raise

    monkeypatch.setattr(FIG, "write_joint_figures", write_joint_figures)
    return raised


def _completed(client, body) -> dict:
    start = client.post("/calibration/joint/generate", json=body).get_json()
    assert start["success"] is True, start
    status = _wait_joint(client, start["job_id"])
    assert status["status"] == "completed", status
    return status


def test_a_job_whose_images_all_read_skips_no_figures(tmp_path, monkeypatch):
    client, body = _joint_route(tmp_path, monkeypatch)
    raised = _figures_loading_each_datum(monkeypatch)

    status = _completed(client, body)

    assert status["figures_skipped"] == {}
    assert status["figures_unwritten"] is None
    assert raised == {}


@pytest.mark.parametrize("name", list(UNREADABLE))
def test_a_camera_whose_images_do_not_read_is_named_in_the_job_with_the_reason(
    tmp_path, monkeypatch, name
):
    client, body = _joint_route(tmp_path, monkeypatch)
    fault = UNREADABLE[name]
    raised = _figures_loading_each_datum(monkeypatch, fault)

    status = _completed(client, body)

    assert status["figures_skipped"] == {
        str(UNREADABLE_CAMERA): f"{type(fault).__name__}: {fault}"
    }
    assert raised == {}


def test_a_fault_of_the_code_in_the_figures_fails_the_job_by_name(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    raised = _figures_loading_each_datum(monkeypatch, TypeError("a coding fault"))

    start = client.post("/calibration/joint/generate", json=body).get_json()
    assert start["success"] is True, start
    status = _wait_joint(client, start["job_id"])

    assert raised == {UNREADABLE_CAMERA: ["TypeError"]}
    assert status["status"] == "failed", status
    assert status["error"] == "TypeError: a coding fault"


@pytest.mark.parametrize(
    "model_type, writer",
    [
        ("pinhole", "write_joint_figures"),
        ("polynomial", "write_joint_polynomial_figures"),
    ],
)
def test_a_figure_folder_that_cannot_be_written_is_named_in_the_job(
    tmp_path, monkeypatch, model_type, writer
):
    real_writer = getattr(FIG, writer)
    client, body = _joint_route(tmp_path, monkeypatch)
    monkeypatch.setattr(FIG, writer, real_writer)
    model_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    figure_dir = model_dir.parent / "figures"
    figure_dir.parent.mkdir(parents=True, exist_ok=True)
    figure_dir.write_text("a file where the figure folder goes")

    status = _completed(client, {**body, "model_type": model_type})

    assert status["figures_unwritten"].startswith("FileExistsError: "), status
    assert repr(str(figure_dir)) in status["figures_unwritten"]  # as OSError quotes it
    assert status["paths"] and all(Path(p).is_file() for p in status["paths"])
