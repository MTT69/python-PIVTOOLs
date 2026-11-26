"""Readers of PIV output folders refuse a run that is running or failed.

Every reader goes through ``run_manifest.require_finished_run`` (or, for a probe
that lists sources, ``unfinished_run_reason``): the viewer, statistics,
calibration apply (and the datum route), and the video maker. A folder with no
manifest, which is every result written before manifests existed, is read as
before. The Run PIV tab's live preview reads the folder of the run in progress
and is the one exemption.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_run_piv_mask_preflight import _two_dataset_rig

from pivtools_core.config import ACTIVE_PATHS_ENV
from pivtools_core.run_manifest import (
    UnfinishedRunError,
    code_version,
    fail_unit,
    finish_unit,
    plan_run_units,
    start_unit,
)

NO_MASKING = {"enabled": False, "mode": "file"}


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: Any):
    """Two datasets x two cameras; the readers see this config."""
    import pivtools_gui.plotting.app.plotting_views as plotting_views
    import pivtools_gui.plotting.app.shared_utils as shared_utils
    import pivtools_gui.video_maker.app.views as video_views

    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    cfg = _two_dataset_rig(tmp_path, NO_MASKING)
    for module in (plotting_views, shared_utils, video_views):
        monkeypatch.setattr(module, "get_config", lambda *a, **k: cfg)
    return cfg


def _unit_folder(cfg, status: str, mode: str = "instantaneous") -> Path:
    """Dataset 0, camera 1, left in ``status`` the way a run leaves it."""
    unit = plan_run_units(cfg, mode)[0]
    start_unit(
        unit,
        "run",
        mode=mode,
        n_pairs=cfg.num_frame_pairs,
        config_snapshot="config_t.yaml",
        run_id="t",
        resume_from_pass=0,
        version=code_version(),
    )
    if status == "failed":
        fail_unit(unit.output_path, ValueError("frame 3 unreadable"))
    elif status == "complete":
        finish_unit(unit.output_path)
    (unit.output_path / "B00001.mat").write_bytes(b"x")
    return unit.output_path


def _viewer_params(cfg) -> dict:
    return {
        "base_path": cfg.base_paths[0],
        "camera": 1,
        "type_name": "instantaneous",
        "endpoint": "",
        "use_merged": False,
        "use_uncalibrated": True,
    }


# ---------------------------------------------------------------- viewer


@pytest.mark.parametrize("status", ["running", "failed"])
def test_the_viewer_refuses_an_unfinished_folder(rig, status):
    from pivtools_gui.plotting.app.shared_utils import validate_and_get_paths

    folder = _unit_folder(rig, status)
    with pytest.raises(UnfinishedRunError, match=f"'{status}'") as excinfo:
        validate_and_get_paths(_viewer_params(rig))
    assert str(folder) in str(excinfo.value)


@pytest.mark.parametrize("status", ["complete", None])
def test_the_viewer_reads_a_complete_folder_and_one_without_a_manifest(rig, status):
    from pivtools_gui.plotting.app.shared_utils import validate_and_get_paths

    if status is None:
        folder = plan_run_units(rig, "instantaneous")[0].output_path
        folder.mkdir(parents=True)
        (folder / "B00001.mat").write_bytes(b"x")
    else:
        folder = _unit_folder(rig, status)
    assert validate_and_get_paths(_viewer_params(rig))["data_dir"] == folder


def test_the_live_run_preview_reads_the_running_folder(rig):
    from pivtools_gui.plotting.app.shared_utils import validate_and_get_paths

    folder = _unit_folder(rig, "running")
    paths = validate_and_get_paths(_viewer_params(rig), live_run_preview=True)
    assert paths["data_dir"] == folder


def test_the_live_run_preview_refuses_a_failed_folder(rig):
    """The exemption is for the run in progress, not for a run that failed."""
    from pivtools_gui.plotting.app.shared_utils import validate_and_get_paths

    _unit_folder(rig, "failed")
    with pytest.raises(UnfinishedRunError, match="'failed'"):
        validate_and_get_paths(_viewer_params(rig), live_run_preview=True)


def test_a_viewer_route_answers_400_with_the_reason(rig):
    from flask import Flask

    from pivtools_gui.errors import register_json_error_handlers
    from pivtools_gui.plotting.app.plotting_views import vector_plot_bp

    _unit_folder(rig, "failed")
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(vector_plot_bp, url_prefix="/backend/plot")
    response = app.test_client().get(
        "/backend/plot/plot_vector?base_path_idx=0&camera=1&is_uncalibrated=1"
        "&frame=1&var=ux"
    )
    assert response.status_code == 400
    assert "frame 3 unreadable" in response.get_json()["error"]


def test_the_viewer_probe_reports_the_unfinished_source_as_unavailable(rig):
    from flask import Flask

    from pivtools_gui.errors import register_json_error_handlers
    from pivtools_gui.plotting.app.plotting_views import vector_plot_bp

    _unit_folder(rig, "failed")
    # The probe asks whether the rig is stereo, which needs the active method.
    rig.data["calibration"] = {"active": "scale_factor"}
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(vector_plot_bp, url_prefix="/backend/plot")
    data = (
        app.test_client()
        .get("/backend/plot/check_available_data?base_path_idx=0&camera=1")
        .get_json()
    )
    source = data["available"]["uncalibrated_instantaneous"]
    assert data["success"] is True
    assert source["exists"] is False
    assert "'failed'" in source["unfinished"]


# ---------------------------------------------------------------- statistics


def test_statistics_refuse_an_unfinished_folder(rig):
    from pivtools_gui.vector_statistics.instantaneous_statistics import (
        VectorStatisticsProcessor,
    )

    folder = _unit_folder(rig, "failed")
    with pytest.raises(UnfinishedRunError, match="'failed'"):
        VectorStatisticsProcessor(
            data_dir=folder,
            base_dir=rig.base_paths[0],
            num_frame_pairs=rig.num_frame_pairs,
            vector_format=rig.vector_format,
            camera=1,
            config=rig,
            use_uncalibrated=True,
        )


# ---------------------------------------------------------------- calibration


def test_calibration_apply_refuses_unfinished_inputs_naming_each(rig):
    from pivtools_gui.calibration.runio import _require_finished_runs

    folder = _unit_folder(rig, "running")
    finished = plan_run_units(rig, "instantaneous")[1].output_path
    units = [
        {"uncal": folder, "label": "output/Cam1"},
        {"uncal1": finished, "uncal2": folder, "label": "output/Cam1_Cam2"},
    ]
    with pytest.raises(UnfinishedRunError) as excinfo:
        _require_finished_runs(units)
    message = str(excinfo.value)
    assert "2 input folder(s)" in message
    assert "output/Cam1:" in message and "output/Cam1_Cam2:" in message


# ---------------------------------------------------------------- video


def test_video_making_refuses_an_unfinished_folder(rig):
    from pivtools_gui.video_maker.video_maker import VideoMaker

    _unit_folder(rig, "failed")
    maker = VideoMaker(base_dir=rig.base_paths[0], camera=1, config=rig)
    result = maker.process_video(data_source="uncalibrated")
    assert result["success"] is False
    assert "'failed'" in result["error"]


def test_the_video_probe_reports_the_unfinished_source_as_unavailable(rig):
    from pivtools_gui.video_maker.app.views import check_video_data_availability

    _unit_folder(rig, "running")
    available = check_video_data_availability(
        rig.base_paths[0], 1, rig.num_frame_pairs, rig.vector_format
    )
    assert available["uncalibrated"]["exists"] is False
    assert "'running'" in available["uncalibrated"]["unfinished"]
