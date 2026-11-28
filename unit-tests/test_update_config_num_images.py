"""``POST /backend/update_config`` refuses a null or blank ``images.num_images``.

The GUI once sent ``num_images: null`` when the field was cleared. ``Config.num_images``
then returned ``None`` and ``per_loop_frame_pairs`` raised ``TypeError`` *after* the
file had been saved, so ``GET /backend/config`` 500'd and the page reported
"Cannot connect to backend server". The route's schema check refuses it before
saving, with the CONFIG_REFUSED body naming the key.
"""

import yaml
from fixtures.configs import make_test_config
from flask import Flask

from pivtools_core.config import Config
from pivtools_gui import app as A
from pivtools_gui.errors import register_json_error_handlers


def _client(tmp_path, monkeypatch):
    yaml_path = make_test_config(
        tmp_path,
        {
            "paths": {
                "base_paths": ["/x"],
                "source_paths": ["/y"],
                "camera_numbers": [1],
                "camera_count": 1,
                "camera_subfolders": [],
            },
            "images": {"num_images": 10, "image_format": ["B%05d.tif"]},
            "calibration": {
                "active": "scale_factor",
                "calibration_sources": [],
                "source": "",
                "source_idx": 0,
            },
        },
    )
    monkeypatch.setattr(A, "get_config", lambda: Config(path=str(yaml_path)))
    monkeypatch.setattr(A, "reload_config", lambda: None)
    app = Flask(__name__)
    app.register_blueprint(A.api_bp)
    register_json_error_handlers(app)
    return app.test_client(), yaml_path


def _refused_issue(response) -> dict:
    """The one issue of a refused update's CONFIG_REFUSED body."""
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    [issue] = body["issues"]
    assert issue["path"] == "images.num_images"
    return issue


def test_null_num_images_is_refused_and_not_saved(tmp_path, monkeypatch):
    client, yaml_path = _client(tmp_path, monkeypatch)
    r = client.post("/backend/update_config", json={"images": {"num_images": None}})
    assert _refused_issue(r)["message"] == "must not be null (expected int)"
    with open(yaml_path) as f:
        assert yaml.safe_load(f)["images"]["num_images"] == 10


def test_blank_and_non_positive_num_images_are_refused(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    for bad, message in (
        ("", "must be a whole number, got str ''"),
        (0, "must be >= 1, got 0"),
        (-3, "must be >= 1, got -3"),
        ("abc", "must be a whole number, got str 'abc'"),
        ("7", "must be a whole number, got str '7'"),
    ):
        r = client.post("/backend/update_config", json={"images": {"num_images": bad}})
        assert _refused_issue(r)["message"] == message, bad


def test_valid_num_images_is_saved(tmp_path, monkeypatch):
    client, yaml_path = _client(tmp_path, monkeypatch)
    r = client.post("/backend/update_config", json={"images": {"num_images": 7}})
    assert r.status_code == 200
    with open(yaml_path) as f:
        assert yaml.safe_load(f)["images"]["num_images"] == 7
