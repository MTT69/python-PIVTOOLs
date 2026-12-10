"""The image-pair viewer routes serve the format they are asked for, or refuse it.

``GET /backend/get_frame_pair`` and ``POST /backend/preload_images`` encode raw frames
as the request's ``format``, one of the encoder's ``ENCODED_IMAGE_FORMATS``. A format
the encoder does not write is refused by name (400, the app's body), never served as
JPEG under the name the viewer asked for: the viewer labels the bytes with that name.
"""

from __future__ import annotations

import numpy as np
import pytest
from flask import Flask

import pivtools_gui.app as gui_app
from pivtools_gui.errors import register_json_error_handlers
from pivtools_gui.utils import ENCODED_IMAGE_FORMATS

PAIR = np.zeros((2, 8, 8), dtype=np.uint16)
NOT_WRITTEN = ["gif", "JPEG", "jpg", ""]


class _Config:
    """The members the image-pair routes read before the frame read."""

    image_format = ("B%05d_A.tif", "B%05d_B.tif")
    num_frame_pairs = 1


@pytest.fixture
def client(monkeypatch):
    """The api blueprint with the app's error handlers; the frame read and the
    background preload are stubbed, the preload recording each start."""
    preloads = []
    monkeypatch.setattr(gui_app, "get_config", lambda: _Config())
    monkeypatch.setattr(gui_app, "read_pair", lambda *a, **k: PAIR)
    monkeypatch.setattr(
        gui_app, "_resolve_loop_read", lambda cfg, src, idx, cam: ("src", idx)
    )
    monkeypatch.setattr(gui_app, "build_piv_camera_path", lambda *a: "src")
    monkeypatch.setattr(gui_app, "make_raw_cache_key", lambda *a: a)
    monkeypatch.setattr(gui_app, "raw_image_cache", {})
    monkeypatch.setattr(gui_app, "FRAME_1_KEYS", set())
    monkeypatch.setattr(
        gui_app, "_preload_surrounding_frames", lambda *a: preloads.append(a)
    )
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    register_json_error_handlers(app)
    client = app.test_client()
    client.preloads = preloads
    return client


def _assert_refused_by_name(resp, img_format: str) -> None:
    body = resp.get_json()
    assert resp.status_code == 400, body
    assert body["success"] is False, body
    assert repr(img_format) in body["error"], body
    assert all(name in body["error"] for name in ENCODED_IMAGE_FORMATS), body


@pytest.mark.parametrize("img_format", NOT_WRITTEN)
def test_a_frame_pair_in_a_format_the_encoder_does_not_write_is_refused(
    client, img_format
):
    resp = client.get(
        "/backend/get_frame_pair",
        query_string={"camera": 1, "idx": 1, "format": img_format},
    )
    _assert_refused_by_name(resp, img_format)
    assert gui_app.raw_image_cache == {}


@pytest.mark.parametrize("img_format", ENCODED_IMAGE_FORMATS)
def test_a_frame_pair_is_served_in_each_format_the_encoder_writes(client, img_format):
    resp = client.get(
        "/backend/get_frame_pair",
        query_string={"camera": 1, "idx": 1, "format": img_format},
    )
    assert resp.status_code == 200, resp.get_json()
    assert set(resp.get_json()) >= {"A", "B"}


@pytest.mark.parametrize("img_format", [*NOT_WRITTEN, 5])
def test_a_preload_in_a_format_the_encoder_does_not_write_is_refused(
    client, img_format
):
    resp = client.post(
        "/backend/preload_images", json={"camera": 1, "format": img_format}
    )
    _assert_refused_by_name(resp, img_format)
    assert client.preloads == []


@pytest.mark.parametrize("img_format", ENCODED_IMAGE_FORMATS)
def test_a_preload_starts_in_each_format_the_encoder_writes(client, img_format):
    resp = client.post(
        "/backend/preload_images", json={"camera": 1, "format": img_format}
    )
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["format"] == img_format
    assert len(client.preloads) == 1
