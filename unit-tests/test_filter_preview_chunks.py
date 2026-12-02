"""POST /backend/filter builds its dask chunks from the batch's own shape (B7).

The preview reads one batch and needs no detected shape: chunking from the
batch itself cannot disagree with the frames, whatever camera they come from.
The route is driven for real; only the readers, the filter and the worker
thread are replaced.
"""

from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest
from flask import Flask

from pivtools_core.config import Config

FRAME_SHAPE = (8, 10)
# A batch size equal to neither the template's 10 nor the 30 the route once fell
# back to, so the response shows which one it read.
CONFIGURED_BATCH_SIZE = 3


def test_filter_preview_chunks_ignore_detected_image_shape(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """The batch reaches the filter whole even when ``image_shape_for`` is not usable."""
    from fixtures.diagnosis import write_config

    import pivtools_gui.app as gui_app

    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)

    seen: List[tuple] = []

    def fake_apply(batch: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        seen.append(batch.shape)
        return batch

    class SyncThread:
        """Runs the target synchronously so the worker's outcome is observable."""

        def __init__(self, target: Any, **kwargs: Any) -> None:
            self._target = target

        def start(self) -> None:
            self._target()

    def forbidden(self: Config, camera: int) -> tuple:
        raise AssertionError("image_shape_for must not be consulted")

    monkeypatch.setattr(
        gui_app, "read_pair", lambda *a, **k: np.zeros((2, *FRAME_SHAPE), np.float32)
    )
    monkeypatch.setattr(gui_app, "load_mask_for_camera", lambda *a, **k: None)
    monkeypatch.setattr(gui_app, "apply_filters_to_batch", fake_apply)
    # Replace the module reference, not threading.Thread itself, which the
    # route's ThreadPoolExecutor also uses.
    monkeypatch.setattr(gui_app, "threading", SimpleNamespace(Thread=SyncThread))
    monkeypatch.setattr(Config, "image_shape_for", forbidden)

    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    response = app.test_client().post(
        "/backend/filter", json={"camera": 1, "start_idx": 1}
    )

    assert response.status_code == 200
    assert seen, "apply_filters_to_batch was never reached"
    assert seen[0][1:] == (2, *FRAME_SHAPE)


def _client(tmp_path: Any, monkeypatch: Any) -> Any:
    from fixtures.diagnosis import write_config

    import pivtools_gui.app as gui_app

    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client()


@pytest.mark.parametrize("idx", [3, -1, "0"])
def test_filter_rejects_out_of_range_source_idx(
    tmp_path: Any, monkeypatch: Any, idx: Any
) -> None:
    """A bad index is a 400 before any worker thread starts (was a silent 200)."""
    import pivtools_gui.app as gui_app

    class NoThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            raise AssertionError("thread started")

    monkeypatch.setattr(gui_app, "threading", SimpleNamespace(Thread=NoThread))
    response = _client(tmp_path, monkeypatch).post(
        "/backend/filter", json={"camera": 1, "start_idx": 1, "source_path_idx": idx}
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == (
        f"source_path_idx {idx} is out of range: 1 source paths configured"
    )


@pytest.mark.parametrize("idx", [-1, 3])
def test_filter_single_frame_rejects_out_of_range_source_idx(
    tmp_path: Any, monkeypatch: Any, idx: int
) -> None:
    """Negative (silently another source today) and too-large indices are a 400 before any read."""
    import pivtools_gui.app as gui_app

    def no_read(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("read attempted")

    monkeypatch.setattr(gui_app, "read_pair", no_read)
    monkeypatch.setattr(gui_app, "_resolve_loop_read", no_read)
    response = _client(tmp_path, monkeypatch).post(
        "/backend/filter_single_frame",
        json={"camera": 1, "frame_idx": 1, "filters": [], "source_path_idx": idx},
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == (
        f"source_path_idx {idx} is out of range: 1 source paths configured"
    )


def test_filter_preview_reads_the_batch_size_from_the_config(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """The preview batch is ``batches.size`` as written; Config refuses a file without it."""
    from fixtures.diagnosis import write_config

    import pivtools_gui.app as gui_app

    write_config(tmp_path, batches={"size": CONFIGURED_BATCH_SIZE})
    monkeypatch.chdir(tmp_path)

    class SyncThread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self._target = target

        def start(self) -> None:
            self._target()

    monkeypatch.setattr(
        gui_app, "read_pair", lambda *a, **k: np.zeros((2, *FRAME_SHAPE), np.float32)
    )
    monkeypatch.setattr(gui_app, "load_mask_for_camera", lambda *a, **k: None)
    monkeypatch.setattr(gui_app, "apply_filters_to_batch", lambda b, *a, **k: b)
    monkeypatch.setattr(gui_app, "threading", SimpleNamespace(Thread=SyncThread))

    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    response = app.test_client().post(
        "/backend/filter", json={"camera": 1, "start_idx": 1}
    )

    assert response.status_code == 200
    assert response.get_json()["batch_length"] == CONFIGURED_BATCH_SIZE


# ----------------------------------------- preview filters checked against the schema
def _refusing_client(tmp_path: Any, monkeypatch: Any) -> Any:
    """The blueprint with the JSON error handlers; reads and worker threads forbidden."""
    from fixtures.diagnosis import write_config

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a refused preview must not read or start work")

    class NoThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            forbidden()

    monkeypatch.setattr(gui_app, "read_pair", forbidden)
    monkeypatch.setattr(gui_app, "_resolve_loop_read", forbidden)
    monkeypatch.setattr(gui_app, "threading", SimpleNamespace(Thread=NoThread))
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    register_json_error_handlers(app)
    return app.test_client()


def _refused_paths(response: Any) -> List[str]:
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    return [issue["path"] for issue in body["issues"]]


def test_filter_preview_refuses_an_incomplete_filter(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """A POD filter without its parameters is refused, not run at hidden defaults."""
    config_file = tmp_path / "config.yaml"
    client = _refusing_client(tmp_path, monkeypatch)
    before = config_file.read_bytes()

    response = client.post(
        "/backend/filter",
        json={"camera": 1, "start_idx": 1, "filters": [{"type": "pod"}]},
    )

    assert _refused_paths(response) == [
        "filters[0].eps_auto_psi",
        "filters[0].eps_auto_sigma",
    ]
    assert config_file.read_bytes() == before


def test_filter_preview_refuses_a_bad_masking_override(
    tmp_path: Any, monkeypatch: Any
) -> None:
    response = _refusing_client(tmp_path, monkeypatch).post(
        "/backend/filter",
        json={"camera": 1, "start_idx": 1, "masking": {"rectangular": {"top": -1}}},
    )

    assert _refused_paths(response) == ["masking.rectangular.top"]


def test_single_frame_preview_refuses_an_incomplete_filter(
    tmp_path: Any, monkeypatch: Any
) -> None:
    response = _refusing_client(tmp_path, monkeypatch).post(
        "/backend/filter_single_frame",
        json={
            "camera": 1,
            "frame_idx": 1,
            "filters": [{"type": "gaussian", "size": [7, 7]}],
        },
    )

    assert _refused_paths(response) == ["filters[0].sigma"]


def test_single_frame_preview_filters_as_a_run_reads_them(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """The filter list reaching the filters is the schema's normalised one."""
    from fixtures.diagnosis import write_config

    import pivtools_cli.processing.dask_pipeline as pipeline
    import pivtools_gui.app as gui_app

    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen: List[list] = []

    def fake_filters(arr: np.ndarray, filter_specs: list, **kwargs: Any) -> np.ndarray:
        seen.append(filter_specs)
        return arr

    monkeypatch.setattr(
        gui_app,
        "_resolve_loop_read",
        lambda cfg, source_idx, idx, camera: ("src", idx),
    )
    monkeypatch.setattr(
        gui_app, "read_pair", lambda *a, **k: np.zeros((2, *FRAME_SHAPE), np.float32)
    )
    monkeypatch.setattr(gui_app, "load_mask_for_camera", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "apply_all_filters_slim", fake_filters)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().post(
        "/backend/filter_single_frame",
        json={
            "camera": 1,
            "frame_idx": 1,
            "filters": [{"type": "Gaussian", "size": [7, 7], "sigma": 1.0}],
        },
    )

    assert response.status_code == 200
    assert seen == [[{"type": "gaussian", "size": [7, 7], "sigma": 1.0}]]


def test_single_frame_preview_without_filters_uses_the_config_filters(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """A request naming no ``filters`` previews config.yaml's, as ``/filter`` does;
    it never previews with none."""
    from fixtures.diagnosis import write_config

    import pivtools_cli.processing.dask_pipeline as pipeline
    import pivtools_gui.app as gui_app

    configured = [{"type": "median", "size": [5, 5]}]
    write_config(tmp_path)
    cfg = Config(path=str(tmp_path / "config.yaml"))
    cfg.data["filters"] = configured
    cfg.save()
    monkeypatch.chdir(tmp_path)
    seen: List[list] = []

    def fake_filters(arr: np.ndarray, filter_specs: list, **kwargs: Any) -> np.ndarray:
        seen.append(filter_specs)
        return arr

    monkeypatch.setattr(
        gui_app,
        "_resolve_loop_read",
        lambda cfg, source_idx, idx, camera: ("src", idx),
    )
    monkeypatch.setattr(
        gui_app, "read_pair", lambda *a, **k: np.zeros((2, *FRAME_SHAPE), np.float32)
    )
    monkeypatch.setattr(gui_app, "load_mask_for_camera", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "apply_all_filters_slim", fake_filters)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().post(
        "/backend/filter_single_frame", json={"camera": 1, "frame_idx": 1}
    )

    assert response.status_code == 200
    assert seen == [configured]
