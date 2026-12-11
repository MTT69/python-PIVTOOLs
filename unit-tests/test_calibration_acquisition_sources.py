"""Calibration with PIVTOOLS Acquisition sources (.pivraw runs, TIFFs with notes).

Locks in:
  * ``.pivraw`` is not a calibration image type. A settings sidecar naming
    it, a live override naming it and a direct frame read of it are all refused
    by name. Calibration images from PIVTOOLS Acquisition are TIFFs with notes.
  * The note files beside those TIFFs are not images: they are neither counted
    nor offered as a source by the calibration folder checks and the source
    diagnosis.
  * An apply and a stereo self-calibration never compare the calibration
    images' pixel frame (camera, view rotation, dark treatment) with the PIV
    images': the user is responsible for calibrating in the PIV images' frame.
    No apply plan, start response or job status carries a frame warning.
  * An apply plans with the PIV run's frame-pair count and self-calibration
    reads its particle images, so a ``.pivraw`` run the reader refuses is
    refused before any job (GUI 400, CLI exit 1), with the reader's own text.

Usage:
    pytest unit-tests/test_calibration_acquisition_sources.py -v
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fixtures.calibration_boards import dot_board  # noqa: E402
from fixtures.configs import make_test_config  # noqa: E402
from fixtures.pivraw import copy_case  # noqa: E402

from pivtools_core.calibration_settings import (  # noqa: E402
    load_settings,
    save_settings,
    settings_path,
)
from pivtools_core.config import Config  # noqa: E402
from pivtools_core.config_schema import ConfigRefused  # noqa: E402
from pivtools_core.image_handling.calibration_loader import (  # noqa: E402
    get_calibration_frame_count,
    read_calibration_frame_at,
    validate_calibration_images,
)
from pivtools_core.image_handling.readers.pivraw_reader import (  # noqa: E402
    PivrawError,
    clear_header_cache,
)
from pivtools_gui.calibration import record as REC  # noqa: E402
from pivtools_gui.calibration import runio  # noqa: E402
from pivtools_gui.calibration.pipeline import build_scale_factor_record  # noqa: E402

DF_CLEAN = "df_2cam_clean"
# Two Mono12p cameras SIM1 and SIM2, view_rotation none, in-run dark.
DF_DARK = "df_2cam_dark"
# Camera 2 missed its first trigger: the reader's alignment refuses the run.
REFUSED_RUN = "df_2cam_missed_trigger_cam2"
# A calibration is taken at another exposure with its own dark.
CAL_DARK_ID = "dark_20261117_090000"
BOARD = "scale_factor"
# The calibration method whose model BOARD names.
METHOD = "scale_factor"
# The keys of a successful apply start response: no frame warnings among them.
APPLY_START_KEYS = {"success", "job_id", "cameras", "n_cameras"}


@pytest.fixture(autouse=True)
def _fresh_reader_caches():
    """The .pivraw header cache is keyed on path and stamps, and tests rewrite
    runs in place."""
    clear_header_cache()
    yield
    clear_header_cache()


def _note(
    view_rotation="none",
    dark_id=CAL_DARK_ID,
    pixel_rule="mono12p",
    camera_serial="SIM1",
) -> dict:
    """A calibration image note as PIVTOOLS Acquisition writes it beside a TIFF."""
    return {
        "format_version": 1,
        "view_rotation": view_rotation,
        "dark_id": dark_id,
        "dark_subtracted": dark_id is not None,
        "pixel_rule": pixel_rule,
        "camera_serial": camera_serial,
    }


def _calibration(tmp_path: Path, notes=None, n_images: int = 2) -> Path:
    """An acquisition-app calibration folder: Cam<k>/%05d.tif, each with its note.

    ``notes`` maps (camera, image number) to a note dict. Unlisted images get
    the note of an unrotated camera SIM<k>. A scale-factor model is saved per
    camera so the apply planner has records.
    """
    notes = notes or {}
    source = tmp_path / "project" / "calibration"
    for cam in (1, 2):
        folder = source / f"Cam{cam}"
        folder.mkdir(parents=True)
        for n in range(1, n_images + 1):
            (folder / f"{n:05d}.tif").write_bytes(b"tif")
            note = notes.get((cam, n), _note(camera_serial=f"SIM{cam}"))
            (folder / f"{n:05d}.tif.json").write_text(
                json.dumps(note), encoding="utf-8"
            )
        REC.save_mono(
            build_scale_factor_record(
                camera=cam,
                origin_px=(0.0, 0.0),
                px_per_mm=10.0,
                dt=1.0,
                x_dir="right",
                y_dir="up",
            ),
            REC.mono_model_dir_for_source(source, cam, BOARD),
        )
    save_settings(
        source, {"image": {"image_format": "%05d.tif", "image_type": "standard"}}
    )
    return source


def _piv_config(tmp_path: Path, run: Path) -> Config:
    """The template config with the .pivraw ``run`` as its one PIV source."""
    overrides = {
        "paths": {
            "base_paths": [str(tmp_path / "results")],
            "source_paths": [str(run)],
            "camera_count": 2,
            "camera_numbers": [1, 2],
        },
        "images": {
            "image_format": ["Camera%d.pivraw"],
            "image_type": "pivraw",
            "num_images": 2,
            "start_index": 1,
            "pairing_preset": "skip_frames",
            "frame_stride": 1,
            "pair_stride": 2,
        },
    }
    return Config(path=str(make_test_config(tmp_path, overrides)))


class _CalConfig:
    """The two Config members the calibration loader reads."""

    def __init__(self, source: Path, camera_count: int = 2):
        self._source = source
        self.camera_count = camera_count
        self.camera_numbers = list(range(1, camera_count + 1))
        self.time_resolved = False

    def get_calibration_source(self, idx: int) -> Path:
        return self._source


def _client(V):
    """The calibration blueprint as the GUI server mounts it, with the app's error
    handlers, which answer a run the reader refuses."""
    from fixtures.backend_app import backend_client

    return backend_client(V.calibration_bp)


def _wait_for_job(client, url: str, timeout_s: float = 20.0) -> dict:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = client.get(url).get_json()
        if status.get("status") in ("completed", "failed", "cancelled"):
            return status
        time.sleep(0.05)
    raise AssertionError(f"job at {url} did not finish in {timeout_s} s")


def _jobs(job_type: str) -> int:
    from pivtools_gui.services.job_manager import job_manager

    return len(job_manager.list_jobs(job_type=job_type))


# ---------------------------------------------------------------------------
# .pivraw is not a calibration image type
# ---------------------------------------------------------------------------

_PIVRAW_REFUSAL = r"'pivraw' is not a calibration image type"


_PIVRAW_SETTINGS_REFUSAL = r"image\.image_type: 'pivraw' is not one of"


def test_settings_naming_pivraw_are_refused(tmp_path):
    """A save naming pivraw writes nothing; a file edited to name it is not read."""
    run = copy_case(tmp_path, DF_CLEAN)
    pivraw = {"image": {"image_format": "Camera%d.pivraw", "image_type": "pivraw"}}
    with pytest.raises(ConfigRefused, match=_PIVRAW_SETTINGS_REFUSAL):
        save_settings(run, pivraw)
    assert not settings_path(run).exists()
    save_settings(
        run, {"image": {"image_format": "%05d.tif", "image_type": "standard"}}
    )
    text = settings_path(run).read_text(encoding="utf-8")
    settings_path(run).write_text(
        text.replace("image_type: standard", "image_type: pivraw"), encoding="utf-8"
    )
    with pytest.raises(ConfigRefused, match=_PIVRAW_SETTINGS_REFUSAL) as exc:
        load_settings(run)
    assert "settings.yaml" in str(exc.value)
    with pytest.raises(ConfigRefused, match=_PIVRAW_SETTINGS_REFUSAL):
        get_calibration_frame_count(2, _CalConfig(run), 0)


def test_a_live_pivraw_override_is_refused(tmp_path):
    """The GUI validates live form values before they are saved: a pivraw format
    typed over a valid TIFF sidecar is refused too."""
    run = copy_case(tmp_path, DF_CLEAN)
    save_settings(
        run, {"image": {"image_format": "%05d.tif", "image_type": "standard"}}
    )
    with pytest.raises(ValueError, match=_PIVRAW_REFUSAL):
        validate_calibration_images(
            1, _CalConfig(run), 0, image_format="Camera%d.pivraw"
        )


def test_a_direct_pivraw_frame_read_is_refused(tmp_path):
    """The calibration CLI reads frames straight through read_calibration_frame_at."""
    run = copy_case(tmp_path, DF_CLEAN)
    with pytest.raises(ValueError, match=_PIVRAW_REFUSAL):
        read_calibration_frame_at(
            camera_path=run,
            camera=1,
            frame_idx=1,
            image_format="Camera%d.pivraw",
            image_type="pivraw",
            num_cameras=2,
        )


# ---------------------------------------------------------------------------
# Note files are not images
# ---------------------------------------------------------------------------


def _real_tiffs(folder: Path, n: int, folder_note: bool = False) -> None:
    """``n`` readable 16-bit TIFFs, each with its note, plus a folder note if asked."""
    import cv2
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        cv2.imwrite(str(folder / f"{i:05d}.tif"), np.full((8, 12), i, np.uint16))
        (folder / f"{i:05d}.tif.json").write_text(json.dumps(_note()), encoding="utf-8")
    if folder_note:
        (folder / "image_note.json").write_text(json.dumps(_note()), encoding="utf-8")


def test_calibration_counts_and_validation_ignore_note_files(tmp_path):
    source = tmp_path / "calibration"
    for cam in (1, 2):
        _real_tiffs(source / f"Cam{cam}", 3)
    save_settings(
        source, {"image": {"image_format": "%05d.tif", "image_type": "standard"}}
    )
    cfg = _CalConfig(source)
    assert tuple(get_calibration_frame_count(1, cfg, 0)) == (3, "files")
    result = validate_calibration_images(1, cfg, 0)
    assert result["valid"] is True, result
    assert result["found_count"] == 3
    assert ".json" not in json.dumps(result.get("sample_files", []))
    assert "json" not in (result.get("found") or "")
    assert not result.get("suggestions")


@pytest.mark.parametrize("picked", ["", "Camera1.pivraw"])
def test_calibration_diagnosis_never_suggests_pivraw(tmp_path, picked):
    """A run folder (or one of its files) picked as a calibration source gets no
    'Switch to .pivraw' fix: that type is refused for calibration. The same
    folder on the Setup page still gets it."""
    from fixtures.diagnosis import make_ctx

    from pivtools_core.image_handling.source_diagnosis import diagnose, scan_source

    run = copy_case(tmp_path, DF_CLEAN)
    path = run / picked if picked else run

    def suggestions(calibration: bool):
        ctx = make_ctx(
            path,
            image_type="standard",
            image_format=("%05d.tif",),
            calibration=calibration,
            pairing_preset=None if calibration else "skip_frames",
        )
        found = diagnose(
            scan_source(path), ctx, 1, run, None, False, detected_start_index=None
        )
        return [s["apply"].get("image_type") for s in found]

    assert "pivraw" not in suggestions(calibration=True)
    assert "pivraw" in suggestions(calibration=False)


def test_source_diagnosis_does_not_list_note_files(tmp_path):
    from pivtools_core.image_handling.source_diagnosis import scan_source

    _real_tiffs(tmp_path / "calibration" / "Cam1", 2)
    _real_tiffs(tmp_path / "export" / "Camera1", 2, folder_note=True)

    scan = scan_source(tmp_path / "calibration" / "Cam1")
    assert scan.root_names == ("00001.tif", "00002.tif")
    assert dict(scan.root_ext_counts) == {".tif": 2}

    (camera1,) = scan_source(tmp_path / "export").subdirs
    assert dict(camera1.ext_counts) == {".tif": 2}


# ---------------------------------------------------------------------------
# An apply never compares pixel frames
# ---------------------------------------------------------------------------

# Notes that disagree with the DF_DARK run on every field that fixes a pixel
# frame: a turned view, no dark, another decode rule, another camera.
_FOREIGN_NOTES = {
    (1, 1): _note(view_rotation="cw90"),
    (1, 2): _note(dark_id=None),
    (2, 1): _note(pixel_rule="bayer_rggb_superpixel_sum", camera_serial="SIM2"),
    (2, 2): _note(camera_serial="OTHER"),
}


def test_an_apply_plan_does_not_compare_the_calibration_notes_with_the_run(
    tmp_path,
):
    """Notes that disagree with the run on every frame field neither refuse nor
    warn: the plan holds one unit per camera and no frame warning."""
    run = copy_case(tmp_path, DF_DARK)
    source = _calibration(tmp_path, _FOREIGN_NOTES)
    units = runio.plan_apply_units(
        _piv_config(tmp_path, run), source, BOARD, False, "instantaneous"
    )
    assert [u["cameras"] for u in units] == [(1,), (2,)]
    assert all("frame_warnings" not in u for u in units)


def test_the_gui_apply_start_and_status_carry_no_frame_warning(tmp_path, monkeypatch):
    import pivtools_gui.calibration.app.views as V

    run = copy_case(tmp_path, DF_DARK)
    source = _calibration(tmp_path, _FOREIGN_NOTES)
    monkeypatch.setattr(V, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(V, "_source_path", lambda idx: source)
    monkeypatch.setattr(V.c2runio, "calibrate_mono_run", lambda *a, **k: ["B1.mat"])
    monkeypatch.setattr(V.c2runio, "stamp_unit", lambda unit, pointer: None)
    client = _client(V)
    resp = client.post(
        "/calibration/apply",
        json={"source_path_idx": 0, "method": METHOD, "stereo": False},
    )
    body = resp.get_json()
    assert resp.status_code == 200 and body["success"] is True, body
    assert set(body) == APPLY_START_KEYS
    status = _wait_for_job(client, f"/calibration/apply/status/{body['job_id']}")
    assert status["status"] == "completed", status
    assert status["warnings"] == []


def test_the_cli_apply_prints_no_frame_warning(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import pivtools_cli.calibration_cli as cal_cli

    run = copy_case(tmp_path, DF_DARK)
    source = _calibration(tmp_path, _FOREIGN_NOTES)
    monkeypatch.setattr(cal_cli, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(cal_cli.runio, "calibrate_mono_run", lambda *a, **k: ["B1.mat"])
    monkeypatch.setattr(cal_cli.runio, "stamp_unit", lambda unit, pointer: None)
    args = SimpleNamespace(
        method=METHOD,
        source=str(source),
        camera=None,
        dt=None,
        z_world=None,
        tilt_x=None,
        tilt_y=None,
        uncalibrated_dir=None,
        calibrated_dir=None,
        all_paths=True,
        type_name="instantaneous",
        model_type=None,
    )
    assert cal_cli.apply_calibration_command(args) == 2
    assert "WARNING" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# A .pivraw run the reader refuses: 400 (GUI) or exit 1 (CLI), never a job
# ---------------------------------------------------------------------------


def _reader_refusal(cfg: Config) -> str:
    """The .pivraw reader's own text for the refused run."""
    with pytest.raises(PivrawError) as exc:
        cfg.num_frame_pairs
    return str(exc.value)


def test_gui_apply_answers_a_refused_run_with_400(tmp_path, monkeypatch):
    import pivtools_gui.calibration.app.views as V

    run = copy_case(tmp_path, REFUSED_RUN)
    refusal = _reader_refusal(_piv_config(tmp_path, run))
    source = _calibration(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(V, "_source_path", lambda idx: source)
    before = _jobs("calibration_apply")
    resp = _client(V).post(
        "/calibration/apply",
        json={"source_path_idx": 0, "method": METHOD, "stereo": False},
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"success": False, "error": refusal}
    assert _jobs("calibration_apply") == before


def test_cli_apply_exits_1_with_the_reader_text(tmp_path, monkeypatch, capsys):
    import pivtools_cli.calibration_cli as cal_cli
    from pivtools_cli import cli

    run = copy_case(tmp_path, REFUSED_RUN)
    refusal = _reader_refusal(_piv_config(tmp_path, run))
    source = _calibration(tmp_path)
    monkeypatch.setattr(cal_cli, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(
        cal_cli.runio, "calibrate_mono_run", lambda *a, **k: pytest.fail("applied")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pivtools-cli",
            "apply-calibration",
            "--method",
            METHOD,
            "--source",
            str(source),
            "--all-paths",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert capsys.readouterr().err.strip() == f"error: {refusal}"


# ---------------------------------------------------------------------------
# Stereo self-calibration: the run is read, the frames are not compared
# ---------------------------------------------------------------------------


def _stereo_calibration(tmp_path: Path, notes=None) -> Path:
    """The app calibration of :func:`_calibration`, plus a pinhole stereo model."""
    from test_calibration_self_cal import _stereo_record

    source = _calibration(tmp_path, notes)
    REC.save_stereo(
        _stereo_record(), REC.stereo_model_dir_for_source(source, 1, 2, "dotboard")
    )
    save_settings(source, {"board": dot_board()})
    return source


def _self_cal_body() -> dict:
    return {
        "source_path_idx": 0,
        "method": "stereo",
        "camera_pair": [1, 2],
        "base_path_idx": 0,
    }


def _cli_self_cal_args(source: Path):
    from types import SimpleNamespace

    from pivtools_gui.calibration import self_cal as SC

    return SimpleNamespace(
        source=str(source),
        camera_pair="1,2",
        base_path_idx=0,
        n_images=None,
        window_size=SC.SELF_CAL_WINDOW_SIZE,
        overlap=SC.SELF_CAL_OVERLAP_PCT,
        no_filters=True,
        no_figures=True,
        model_type=None,
    )


def test_gui_self_cal_answers_a_refused_run_with_400(tmp_path, monkeypatch):
    import pivtools_gui.calibration.app.views as V

    run = copy_case(tmp_path, REFUSED_RUN)
    refusal = _reader_refusal(_piv_config(tmp_path, run))
    source = _stereo_calibration(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(V, "_source_path", lambda idx: source)
    before = _jobs("calibration_self_cal")
    resp = _client(V).post("/calibration/self_cal/run", json=_self_cal_body())
    assert resp.status_code == 400
    assert resp.get_json() == {"success": False, "error": refusal}
    assert _jobs("calibration_self_cal") == before


def test_cli_self_calibrate_refuses_a_refused_run(tmp_path, monkeypatch):
    import pivtools_cli.calibration_cli as cal_cli

    run = copy_case(tmp_path, REFUSED_RUN)
    refusal = _reader_refusal(_piv_config(tmp_path, run))
    source = _stereo_calibration(tmp_path)
    monkeypatch.setattr(cal_cli, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(
        cal_cli.c2sc, "load_particle_pairs", lambda *a, **k: pytest.fail("loaded")
    )
    with pytest.raises(PivrawError) as exc:
        cal_cli.self_calibrate_command(_cli_self_cal_args(source))
    assert str(exc.value) == refusal


def test_gui_self_cal_starts_without_comparing_frames(tmp_path, monkeypatch):
    """Foreign notes start the job; the start response carries no warning."""
    import pivtools_gui.calibration.app.views as V

    class _Loaded(Exception):
        pass

    def _load(*a, **k):
        raise _Loaded

    run = copy_case(tmp_path, DF_DARK)
    source = _stereo_calibration(tmp_path, _FOREIGN_NOTES)
    monkeypatch.setattr(V, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(V, "_source_path", lambda idx: source)
    monkeypatch.setattr(V.c2sc, "load_particle_pairs", _load)
    client = _client(V)
    resp = client.post("/calibration/self_cal/run", json=_self_cal_body())
    body = resp.get_json()
    assert resp.status_code == 200, body
    assert set(body) == {"success", "job_id"}
    status = _wait_for_job(client, f"/calibration/self_cal/status/{body['job_id']}")
    assert status["status"] == "failed", status
    assert "warnings" not in status


def test_cli_self_calibrate_reaches_the_image_load_without_comparing_frames(
    tmp_path, monkeypatch
):
    import pivtools_cli.calibration_cli as cal_cli

    class _Loaded(Exception):
        pass

    def _load(*a, **k):
        raise _Loaded

    run = copy_case(tmp_path, DF_DARK)
    source = _stereo_calibration(tmp_path, _FOREIGN_NOTES)
    monkeypatch.setattr(cal_cli, "get_config", lambda: _piv_config(tmp_path, run))
    monkeypatch.setattr(cal_cli.c2sc, "load_particle_pairs", _load)
    with pytest.raises(_Loaded):
        cal_cli.self_calibrate_command(_cli_self_cal_args(source))
