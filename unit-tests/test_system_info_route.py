"""GET /backend/system_info reports the processing settings config.yaml holds.

Config refuses a file that lacks any of them, so the route reads each one as
written and carries no fallback of its own.
"""

from pathlib import Path
from typing import Any

from flask import Flask

# Values equal to neither the template nor the fallbacks the route once carried
# (omp_threads 1, dask_workers_per_node 1, dask_memory_limit "12GB"), so the
# response shows the route read the file.
CONFIGURED_PROCESSING = {
    "omp_threads": 3,
    "dask_workers_per_node": 2,
    "dask_memory_limit": "6GB",
}


def test_system_info_reports_the_configured_processing_settings(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from fixtures.diagnosis import write_config

    import pivtools_gui.app as gui_app

    cfg = write_config(tmp_path, processing=CONFIGURED_PROCESSING)
    monkeypatch.setattr(gui_app, "get_config", lambda: cfg)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().get("/backend/system_info")

    assert response.status_code == 200
    dask = response.get_json()["dask"]
    assert dask["omp_threads"] == CONFIGURED_PROCESSING["omp_threads"]
    assert dask["workers_per_node"] == CONFIGURED_PROCESSING["dask_workers_per_node"]
    assert dask["memory_limit"] == CONFIGURED_PROCESSING["dask_memory_limit"]
    assert dask["backend"] == "cpu"
