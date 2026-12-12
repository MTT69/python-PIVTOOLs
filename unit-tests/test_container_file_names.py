"""A container's file name per camera: one rule, from the scan to the first frame.

``.cine`` and ``.pivraw`` hold one camera per file. On the 12 Dec 2026 rig day a
folder holding one acquisition run file, ``Camera1.pivraw``, was scanned to the
literal pattern ``Camera1.pivraw``; validation then failed with Python's "not all
arguments converted during string formatting", because the readers formatted the
pattern with the camera number. These tests drive what the Setup page drives:
the detect route's fill is written into a real config, and the validate route
reads the first frame from it.

- A ``.pivraw`` run's pattern is always ``Camera%d.pivraw``: the scan answers it
  for one camera or several, and the config refuses any other.
- A single ``.cine`` named literally reads end to end (validation, image shape,
  pair preview, the blank-frame message).
- A typed pattern that cannot name a camera's file is refused in plain words
  saying what ``%d`` means, never with the raw Python error.

No ``.cine`` sample exists here, so cinereader's two I/O calls are replaced by a
stand-in; everything between the routes and those calls is production code.

Run:
    pytest unit-tests/test_container_file_names.py -v
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.pivraw import copy_case
from fixtures.refusals import issues_at_read
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pivtools_gui.app as gui_app  # noqa: E402
from pivtools_core.config import Config  # noqa: E402
from pivtools_core.config_schema.spec import PIVRAW_IMAGE_FORMAT  # noqa: E402
from pivtools_core.image_handling import load_images  # noqa: E402
from pivtools_core.image_handling.readers import cine_reader  # noqa: E402
from pivtools_core.run_errors import BlankPairError  # noqa: E402
from pivtools_gui.errors import register_json_error_handlers  # noqa: E402
from pivtools_gui.source_picker.views import (  # noqa: E402
    FILL_CONFIG_KEYS,
    source_picker_bp,
)

# Frames in the stand-in .cine, and its frame shape (rows, columns).
CINE_FRAMES = 6
CINE_SHAPE = (4, 6)
# Pairing preset -> (frame_stride, pair_stride), as the Setup page writes them.
PRESET_STRIDES = {"time_resolved": (1, 1), "skip_frames": (1, 2)}
# The words Python's %-formatting uses when a pattern does not fit one number.
RAW_FORMAT_ERRORS = ("not all arguments converted", "not enough arguments")


@pytest.fixture
def cine_stand_in(monkeypatch):
    """cinereader's header and frame reads: frame n is filled with n + 1."""
    meta = SimpleNamespace(FirstImageNo=0, ImageCount=CINE_FRAMES)
    cine_reader.clear_metadata_cache()
    monkeypatch.setattr(
        cine_reader,
        "cr",
        SimpleNamespace(
            read_metadata=lambda _path: meta,
            read_image=lambda _m, _p, n: np.full(CINE_SHAPE, n + 1, dtype=np.uint16),
        ),
    )
    yield
    cine_reader.clear_metadata_cache()


def _detect(path: Path) -> dict:
    """The detect route's answer for ``path`` on Setup (not calibration)."""
    app = Flask(__name__)
    app.register_blueprint(source_picker_bp, url_prefix="/backend")
    register_json_error_handlers(app)
    response = app.test_client().post(
        "/backend/source_picker/detect", json={"path": str(path), "calibration": False}
    )
    assert response.status_code == 200, response.get_json()
    answer = response.get_json()
    assert answer["status"] == "applied", answer["reason"]
    return answer


def _config_from_fill(tmp_path: Path, apply: dict, num_images: int) -> Config:
    """A config holding ``apply`` as the Setup page writes a fill."""
    overrides: dict = {
        "paths": {"base_paths": [str(tmp_path / "out")]},
        "images": {"num_images": num_images},
    }
    for key, value in apply.items():
        section, name = FILL_CONFIG_KEYS[key]
        overrides.setdefault(section, {})[name] = (
            [value] if key == "source_path" else value
        )
    frame_stride, pair_stride = PRESET_STRIDES[apply["pairing_preset"]]
    overrides["images"].update(frame_stride=frame_stride, pair_stride=pair_stride)
    return Config(path=str(make_test_config(tmp_path, overrides)))


def _validate(config: Config, monkeypatch) -> dict:
    """The validate route's per-camera details for ``config``."""
    monkeypatch.setattr(gui_app, "get_config", lambda: config)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    response = app.test_client().post("/backend/validate_files", json={})
    assert response.status_code == 200
    return response.get_json()["details"]


def _cine_config(tmp_path: Path, pattern: str) -> Config:
    """One camera reading ``pattern`` in ``tmp_path`` as overlapping pairs."""
    overrides = {
        "paths": {
            "source_paths": [str(tmp_path)],
            "base_paths": [str(tmp_path / "out")],
            "camera_count": 1,
            "camera_numbers": [1],
        },
        "images": {
            "image_type": "cine",
            "image_format": [pattern],
            "num_images": CINE_FRAMES,
            "pairing_preset": "time_resolved",
            "start_index": 1,
            "frame_stride": 1,
            "pair_stride": 1,
        },
    }
    return Config(path=str(make_test_config(tmp_path, overrides)))


# ------------------------------------------------------------------- .pivraw


@pytest.mark.parametrize(
    "case, cameras, pairing",
    [
        ("tr_bayer_clean", [1], "time_resolved"),
        ("df_2cam_clean", [1, 2], "skip_frames"),
    ],
    ids=["one camera", "two cameras"],
)
def test_a_pivraw_run_is_detected_with_the_fixed_pattern_and_validates(
    tmp_path, monkeypatch, case, cameras, pairing
):
    run = copy_case(tmp_path, case)
    answer = _detect(run)

    assert answer["apply"]["image_type"] == "pivraw"
    assert answer["apply"]["image_format"] == [PIVRAW_IMAGE_FORMAT]
    assert answer["apply"]["camera_count"] == len(cameras)
    assert answer["apply"]["camera_numbers"] == cameras
    assert answer["apply"]["pairing_preset"] == pairing

    details = _validate(_config_from_fill(tmp_path, answer["apply"], 3), monkeypatch)
    for camera in cameras:
        found = details[f"camera_{camera}"]
        assert found["status"] == "ok", found["error"]
        assert found["first_frame"] == "exists"


def test_a_pivraw_run_folder_holding_only_camera_2_is_camera_2(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    for name in ("Camera1.pivraw", "Camera1.pivraw.idx", "Camera1.pivraw.json"):
        (run / name).unlink()

    apply = _detect(run)["apply"]

    assert apply["image_format"] == [PIVRAW_IMAGE_FORMAT]
    assert apply["camera_count"] == 2
    assert apply["camera_numbers"] == [2]


@pytest.mark.parametrize("typed", ["Camera1.pivraw", "Cam%d.pivraw", "run%d.cine"])
def test_a_pivraw_config_with_any_other_pattern_is_refused_saying_why(tmp_path, typed):
    run = copy_case(tmp_path, "tr_bayer_clean")
    path = make_refused_test_config(
        tmp_path,
        {
            "paths": {
                "source_paths": [str(run)],
                "base_paths": [str(tmp_path / "out")],
            },
            "images": {
                "image_type": "pivraw",
                "image_format": [PIVRAW_IMAGE_FORMAT],
                "pairing_preset": "time_resolved",
            },
        },
        {"images": {"image_format": [typed]}},
    )

    (issue,) = issues_at_read(path)

    assert issue.path == "images.image_format"
    assert PIVRAW_IMAGE_FORMAT in str(issue)
    assert "camera number" in str(issue)


# --------------------------------------------------------------------- .cine


def test_a_single_cine_is_detected_by_name_and_validates(
    tmp_path, monkeypatch, cine_stand_in
):
    (tmp_path / "run.cine").write_bytes(b"")
    answer = _detect(tmp_path)

    assert answer["apply"]["image_format"] == ["run.cine"]
    assert answer["apply"]["camera_numbers"] == [1]

    config = _config_from_fill(tmp_path, answer["apply"], CINE_FRAMES)
    found = _validate(config, monkeypatch)["camera_1"]

    assert found["status"] == "ok", found["error"]
    assert found["first_frame"] == "exists"
    assert found["actual_count"] == CINE_FRAMES


def test_a_single_cine_named_literally_gives_its_image_shape(tmp_path, cine_stand_in):
    (tmp_path / "run.cine").write_bytes(b"")

    assert _cine_config(tmp_path, "run.cine").image_shape_for(1) == CINE_SHAPE


def test_a_single_cine_named_literally_lists_its_pairs(tmp_path, monkeypatch):
    (tmp_path / "run.cine").write_bytes(b"")
    config = _cine_config(tmp_path, "run.cine")
    monkeypatch.setattr(gui_app, "get_config", lambda: config)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().get("/backend/preview_frame_pairs?count=1")

    assert response.status_code == 200
    assert response.get_json()["pairs"][0]["frame_a"] == "run.cine frame 1"


def test_a_blank_frame_in_a_literal_cine_names_the_file(tmp_path, monkeypatch):
    (tmp_path / "run.cine").write_bytes(b"")
    meta = SimpleNamespace(FirstImageNo=0, ImageCount=CINE_FRAMES)
    cine_reader.clear_metadata_cache()
    monkeypatch.setattr(
        cine_reader,
        "cr",
        SimpleNamespace(
            read_metadata=lambda _path: meta,
            read_image=lambda _m, _p, _n: np.zeros(CINE_SHAPE, dtype=np.uint16),
        ),
    )
    config = _cine_config(tmp_path, "run.cine")

    with pytest.raises(BlankPairError) as blank:
        load_images._read_batch(1, 1, tmp_path, 1, config)
    cine_reader.clear_metadata_cache()

    assert f"{tmp_path / 'run.cine'} frame 1" in str(blank.value)


@pytest.mark.parametrize(
    "typed", ["Camera%d_%d.cine", "Camera1.cine%", "run_100%.cine"]
)
def test_a_typed_cine_pattern_that_cannot_name_the_file_says_what_d_means(
    tmp_path, monkeypatch, cine_stand_in, typed
):
    (tmp_path / "Camera1.cine").write_bytes(b"")
    config = _cine_config(tmp_path, typed)

    found = _validate(config, monkeypatch)["camera_1"]

    assert found["status"] == "error"
    assert typed in found["error"]
    assert "%d stands for the camera number" in found["error"]
    assert not any(raw in found["error"] for raw in RAW_FORMAT_ERRORS)
