"""Which statistics a run computes comes from the request or the config, never a default.

``VectorStatisticsProcessor.process`` computes the statistics it is asked for, or,
asked for none, the ones ``statistics.enabled_methods`` enables in the config it was
given. With no config, or nothing enabled, it fails naming the setting instead of
computing a built-in list.

``POST /backend/statistics/calculate`` refuses a requested statistic it does not
know with a 400 naming the allowed ones, before anything is saved or started.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fixtures.configs import make_test_config
from fixtures.vector_sets import write_vector_set
from flask import Flask

from pivtools_core.config import Config
from pivtools_core.config_schema.spec import STATISTICS_METHODS
from pivtools_gui.errors import register_json_error_handlers
from pivtools_gui.vector_statistics.app.views import statistics_bp
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

NUM_FRAMES = 3
VECTOR_FORMAT = "%05d.mat"
URL = "/backend/statistics/calculate"
UNKNOWN = "mean_peak_height"


def _config(directory: Path, enabled: tuple) -> Config:
    """A config enabling exactly ``enabled``, read from ``directory``."""
    path = make_test_config(
        directory,
        {
            "paths": {"base_paths": [str(directory)]},
            "images": {"num_images": NUM_FRAMES},
            "statistics": {
                "enabled_methods": {m: m in enabled for m in STATISTICS_METHODS}
            },
        },
    )
    return Config(path)


def _processor(tmp_path: Path, config) -> VectorStatisticsProcessor:
    data_dir = tmp_path / "calibrated_piv" / str(NUM_FRAMES) / "Cam1" / "instantaneous"
    write_vector_set(data_dir, NUM_FRAMES, with_ensemble=False)
    return VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=tmp_path,
        num_frame_pairs=NUM_FRAMES,
        vector_format=VECTOR_FORMAT,
        config=config,
    )


def test_with_none_requested_the_configs_enabled_statistics_are_computed(tmp_path):
    proc = _processor(tmp_path, _config(tmp_path, ("mean_velocity",)))

    result = proc.process(save_figures=False)

    assert result["success"], result.get("error")
    assert result["stats"] == ["mean_velocity"]


def test_with_none_requested_and_none_enabled_the_run_fails_naming_the_setting(
    tmp_path,
):
    proc = _processor(tmp_path, _config(tmp_path, ()))

    result = proc.process(save_figures=False)

    assert not result["success"]
    assert "statistics.enabled_methods" in result["error"]
    assert not proc.mean_stats_dir.exists()


def test_with_none_requested_and_no_config_the_run_fails(tmp_path):
    proc = _processor(tmp_path, None)

    result = proc.process(save_figures=False)

    assert not result["success"]
    assert "statistics.enabled_methods" in result["error"]
    assert not proc.mean_stats_dir.exists()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The statistics blueprint on a bare app, reading a test config in tmp_path."""
    _config(tmp_path, ("mean_velocity",))
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(statistics_bp, url_prefix="/backend")
    return app.test_client()


@pytest.mark.parametrize("source_endpoint", ["regular", "uncalibrated"])
def test_an_unknown_requested_statistic_is_refused_naming_the_allowed_ones(
    client, tmp_path: Path, source_endpoint: str
):
    before = (tmp_path / "config.yaml").read_bytes()

    res = client.post(
        URL,
        json={
            "base_path_idx": 0,
            "requested_statistics": ["mean_velocity", UNKNOWN],
            "source_endpoint": source_endpoint,
        },
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert UNKNOWN in error
    assert all(name in error for name in STATISTICS_METHODS)
    assert (tmp_path / "config.yaml").read_bytes() == before


def test_a_requested_statistics_value_that_is_not_a_list_is_refused(client):
    res = client.post(
        URL, json={"base_path_idx": 0, "requested_statistics": "mean_velocity"}
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    assert "requested_statistics" in res.get_json()["error"]
