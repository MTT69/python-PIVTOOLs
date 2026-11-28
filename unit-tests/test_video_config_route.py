"""The video settings route saves each posted value as posted, or refuses it.

``POST /backend/video/config`` writes the posted video settings into config.yaml.
A value the config cannot hold (a frame rate of 30.7, a frame rate given as text)
is refused by the config schema with the app's 400 CONFIG_REFUSED body and
config.yaml is left as it was: no value is rounded or converted on the way.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_test_config
from flask import Flask

from pivtools_gui.errors import (
    CONFIG_REFUSED,
    REFUSED_CHANGE_STATUS,
    register_json_error_handlers,
)
from pivtools_gui.video_maker.app.views import video_maker_bp

URL = "/backend/video/config"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The video blueprint on a bare app, reading a test config.yaml in tmp_path."""
    make_test_config(tmp_path, {"paths": {"base_paths": [str(tmp_path)]}})
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(video_maker_bp, url_prefix="/backend/video")
    return app.test_client()


def _saved_video(directory: Path) -> dict:
    return yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))[
        "video"
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("fps", 30.7),
        ("fps", "fast"),
        ("fps", "24"),
        ("crf", 15.5),
        ("camera", "two"),
        ("cmap", 5),
    ],
)
def test_a_value_the_config_cannot_hold_is_refused_and_nothing_is_saved(
    client, tmp_path: Path, key: str, value
) -> None:
    before = (tmp_path / "config.yaml").read_bytes()

    res = client.post(URL, json={key: value})

    assert res.status_code == REFUSED_CHANGE_STATUS, res.get_data(as_text=True)
    body = res.get_json()
    assert body["status"] == CONFIG_REFUSED
    assert [issue["path"] for issue in body["issues"]] == [f"video.{key}"]
    assert (tmp_path / "config.yaml").read_bytes() == before


def test_the_posted_settings_are_saved_as_posted(client, tmp_path: Path) -> None:
    posted = {
        "fps": 24,
        "crf": 20,
        "camera": 2,
        "run": 3,
        "base_path_idx": 0,
        "cmap": "plasma",
        "variable": "uy",
        "resolution": "4k",
    }

    res = client.post(URL, json=posted)

    assert res.status_code == 200, res.get_data(as_text=True)
    saved = _saved_video(tmp_path)
    assert {key: saved[key] for key in posted} == posted
    assert res.get_json()["updated"] == posted
