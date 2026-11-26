"""The GUI's Setup file check and the run's check agree, because they are one check.

``POST /backend/validate_files`` reads the first and last pair and counts files.
A frame missing between them, with an extra file keeping the count right, passed
there and was refused only when the run started. The route now includes the run's
own frame-file check (``validation.validate_pair_files``) for the dataset and
camera it reports, so both name the same missing file.
"""

import numpy as np
import tifffile
from fixtures.diagnosis import piv_route_response, write_config

from pivtools_core.validation import validate_config, validate_pair_files

N_PAIRS = 3
FRAME_SHAPE = (8, 12)
MISSING = "B00002_B.tif"


def _recording(tmp_path, missing=(MISSING,), extra=("B00004_B.tif",)):
    """Three A/B pairs in ``src``; ``missing`` left out, ``extra`` added."""
    src = tmp_path / "src"
    src.mkdir()
    names = [f"B{p:05d}_{r}.tif" for p in range(1, N_PAIRS + 1) for r in "AB"]
    for name in [n for n in names if n not in missing] + list(extra):
        frame = np.full(FRAME_SHAPE, 100, np.uint16)
        frame[-1, -1] += 1  # not a constant frame
        tifffile.imwrite(src / name, frame)
    (tmp_path / "out").mkdir()
    paths = {"source_paths": [str(src)], "base_paths": [str(tmp_path / "out")]}
    images = {
        "image_format": ["B%05d_A.tif", "B%05d_B.tif"],
        "frame_stride": 0,
        "pair_stride": 1,
        "start_index": 1,
        "num_images": N_PAIRS,
    }
    return paths, images


def _gui_camera_1(tmp_path, monkeypatch, paths, images):
    response = piv_route_response(tmp_path, monkeypatch, paths=paths, images=images)
    assert response.status_code == 200
    body = response.get_json()
    return body["valid"], body["details"]["camera_1"]


def test_a_missing_b_frame_fails_the_gui_check_with_the_runs_finding(
    tmp_path, monkeypatch
):
    paths, images = _recording(tmp_path)
    cfg = write_config(tmp_path, paths=paths, images=images)
    run_findings = validate_pair_files(cfg)
    assert len(run_findings) == 1 and MISSING in run_findings[0]
    valid, message, _ = validate_config(cfg, ("instantaneous",))
    assert not valid and run_findings[0] in message

    valid, camera = _gui_camera_1(tmp_path, monkeypatch, paths, images)
    assert not valid
    assert camera["status"] == "error"
    assert run_findings[0] in camera["error"]


def test_a_complete_recording_passes_both_checks(tmp_path, monkeypatch):
    paths, images = _recording(tmp_path, missing=(), extra=())
    cfg = write_config(tmp_path, paths=paths, images=images)
    assert validate_pair_files(cfg) == []
    assert validate_config(cfg, ("instantaneous",))[0]

    valid, camera = _gui_camera_1(tmp_path, monkeypatch, paths, images)
    assert valid and camera["status"] == "ok", camera["error"]


def test_a_missing_last_frame_is_named_once(tmp_path, monkeypatch):
    """The last-pair read and the pair-file check found the same file."""
    last_b = f"B{N_PAIRS:05d}_B.tif"
    paths, images = _recording(tmp_path, missing=(last_b,), extra=())
    valid, camera = _gui_camera_1(tmp_path, monkeypatch, paths, images)
    assert not valid and camera["status"] == "error"
    assert camera["error"].count(last_b) == 1, camera["error"]


def test_an_unexpected_camera_error_is_logged_with_its_traceback(tmp_path, monkeypatch):
    import pivtools_gui.app as gui_app

    logged = []
    monkeypatch.setattr(gui_app.logger, "exception", lambda msg, *a: logged.append(msg))

    def broken(*args, **kwargs):
        raise RuntimeError("camera path exploded")

    monkeypatch.setattr(gui_app, "build_piv_camera_path", broken)
    paths, images = _recording(tmp_path, missing=(), extra=())
    valid, camera = _gui_camera_1(tmp_path, monkeypatch, paths, images)
    assert not valid and camera["error"] == "camera path exploded"
    assert len(logged) == 1 and "camera 1" in logged[0]
