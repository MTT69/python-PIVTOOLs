"""Every calibration route refuses a request field of the wrong type by name: a 400 whose
error names the field and quotes the value, never a 500, a success or "nothing there".

The routes are read from the Flask url_map of an app mounting both calibration blueprints
as the GUI server does, so a new route fails
:func:`test_every_calibration_route_has_a_row` until its row is written here. Each row is
a request the route accepts and the request fields it reads, each with the kind of value
it expects. Each case sends the row's request with ONE field replaced by a value of the
wrong kind (a flag, text, a list, a fraction), whether the field is required or optional:
a corrupt optional field is refused, never ignored.

The routes run for real on renders of a flat dot board (source 0) and a source drawing a
stepped board (source 1); only the config, the frame count, the image reads and the job
start are stubbed. A job start raises, so a corrupt value that reaches one is a 500 that
names the stub, never a background thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
from dot_board_render import render_board
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import dot_board, stepped_board

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration.app import stepped_views as S
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.dot_board import detector_board
from pivtools_gui.errors import API_PREFIX
from pivtools_gui.services.job_manager import job_manager

FMT = "cal_%03d.tif"
PITCH_MM = 10.0
SIZE = (640, 480)
EXTENT = {"A": (8, 6)}
TILTS = ((12.0, -15.0, 4.0), (-14.0, 10.0, -6.0), (6.0, 20.0, 9.0))
N_VIEWS = len(TILTS)
FLAT_SOURCE = 0
STEPPED_SOURCE = 1

# The kinds of value a request field expects. Each names the values of the wrong kind a
# case sends in its place: in a JSON body, and in a query string (where every value is
# text, so a kind whose every wrong value is a JSON type has none there).
WHOLE = "a whole number"
NUMBER = "a finite number"
FLAG = "true or false"
STEREO = "the stereo flag (true/false, 1/0)"
TEXT = "text"
METHOD = "a calibration method"
MODEL_TYPE = "a model type"
# A mono-only model type names no stereo record, and a polynomial3d or a scale factor
# no joint one: each is refused by name where the route does not serve it.
STEREO_MODEL_TYPE = "a stereo model type"
PLANAR_MODEL_TYPE = "a planar model type"
PREVIEW_FORMAT = "a preview image format"
POINT = "an [x, y] point"
PAIR = "a camera pair"
MAPPING = "a mapping"
WHOLE_LIST = "a list of whole numbers"
LIST = "a list"
IMAGE = "an image [camera, frame]"
INDEX = "an index [column, row]"

_JSON_BAD: Dict[str, Tuple[Any, ...]] = {
    WHOLE: (True, "abc", [1], 2.5),
    NUMBER: (True, "abc", [1]),
    FLAG: ("false", 1, [True], 2.5),
    STEREO: ("maybe", [True], 2.5),
    TEXT: (True, 5, [1]),
    METHOD: (True, [1], "abc"),
    MODEL_TYPE: (True, [1], "abc"),
    STEREO_MODEL_TYPE: (True, [1], "abc", "polynomial", "scale_factor"),
    PLANAR_MODEL_TYPE: (True, [1], "abc", "polynomial3d", "scale_factor"),
    POINT: (True, "abc", [1], 2.5),
    PAIR: (True, 2.5, "abc", [1, "x"], [True, 2]),
    MAPPING: (True, "abc", [1], 2.5),
    WHOLE_LIST: (True, "abc", [True], [2.5]),
    LIST: (True, "abc", 2.5),
    IMAGE: (True, "abc", [1], [1, 2.5], [0, 1], [1, 2, 3]),
    INDEX: (True, "abc", [1], [1, 2.5], [True, 0], [1, 2, 3]),
}
_QUERY_BAD: Dict[str, Tuple[str, ...]] = {
    WHOLE: ("true", "abc", "[1]", "2.5"),
    FLAG: ("maybe", "2.5", "[1]"),
    STEREO: ("maybe", "2.5", "[1]"),
    TEXT: (),
    METHOD: ("abc",),
    MODEL_TYPE: ("abc",),
    STEREO_MODEL_TYPE: ("abc", "polynomial", "scale_factor"),
    PLANAR_MODEL_TYPE: ("abc", "polynomial3d", "scale_factor"),
    PREVIEW_FORMAT: ("gif", "jpg", "JPEG", "abc"),
    PAIR: ("abc", "1,x", "true,2", "1.5,2"),
    WHOLE_LIST: ("abc", "1,x", "true", "2.5"),
}


@dataclass(frozen=True)
class Row:
    """One request a route accepts, and the request fields it reads with their kinds."""

    verb: str
    rule: str
    request: Dict[str, Any]
    fields: Dict[str, str] = field(default_factory=dict)
    name: str = ""

    @property
    def label(self) -> str:
        return f"{self.verb} {self.rule}{' ' + self.name if self.name else ''}"


# --- the valid requests --------------------------------------------------------------
_FLAT = {"source_path_idx": FLAT_SOURCE}
_DETECT = {
    **_FLAT,
    "method": "planar",
    "camera": 1,
    "image_format": FMT,
    "image_type": "standard",
    "frame_total": N_VIEWS,
}
_DETECT_STEREO = {**_DETECT, "method": "stereo", "camera_pair": [1, 2]}
_RESTORE = {k: v for k, v in _DETECT.items() if k != "image_type"}
_RESTORE_STEREO = {**_RESTORE, "method": "stereo", "camera_pair": [1, 2]}
_GENERATE = {**_DETECT, "dt": 1.0, "datum_frame": 1, "no_figures": True}
_GENERATE_STEREO = {**_DETECT_STEREO, "dt": 1.0, "datum_frame": 1, "no_figures": True}
_LOCATION = {
    "camera": 1,
    "merged": False,
    "is_uncalibrated": False,
    "type_name": "instantaneous",
    "is_stereo": False,
}
_JOINT = {
    **_FLAT,
    "method": "planar",
    "cameras": [1, 2],
    "n_views": N_VIEWS,
    "image_format": FMT,
    "image_type": "standard",
}
_SELF_CAL = {**_FLAT, "method": "stereo", "camera_pair": [1, 2]}
_STEPPED = {"source_path_idx": STEPPED_SOURCE, "method": "planar", "camera": 1}

# --- the fields each route reads, by kind ----------------------------------------------
_SOURCE = {"source_path_idx": WHOLE}
_BOARD = {"method": METHOD, **_SOURCE}
_IMAGE = {"image_format": TEXT, "image_type": TEXT}
_MONO = {**_BOARD, "camera": WHOLE, "stereo": STEREO}
_DETECT_FIELDS = {**_MONO, **_IMAGE, "frame_total": WHOLE}
_RESTORE_FIELDS = {**_MONO, "image_format": TEXT, "frame_total": WHOLE}
_PLANE = {"z_world": NUMBER, "tilt_x": NUMBER, "tilt_y": NUMBER}
_JOINT_FIELDS = {
    **_BOARD,
    **_IMAGE,
    "cameras": WHOLE_LIST,
    "n_views": WHOLE,
    "frame_total": WHOLE,
}
_CLICKS = {
    "origin": {"px": [100.0, 100.0]},
    "x_axis": {"px": [140.0, 100.0]},
    "y_axis": {"px": [100.0, 60.0]},
    "origin_mm": None,
}

ROWS: List[Row] = [
    Row("GET", "/calibration/settings", _FLAT, _SOURCE),
    Row("POST", "/calibration/settings/reset", _FLAT, _SOURCE),
    Row("GET", "/calibration/defaults", {}),
    Row(
        "POST",
        "/calibration/settings",
        {**_FLAT, "settings": {"rig": {"dt": 1.0}}},
        {**_SOURCE, "settings": MAPPING},
    ),
    Row(
        "POST",
        "/calibration/validate",
        {**_FLAT, "camera": 1, "image_format": FMT, "image_type": "standard"},
        {**_SOURCE, **_IMAGE, "camera": WHOLE, "frame_total": WHOLE},
    ),
    Row(
        "POST",
        "/calibration/detect_datum",
        {**_DETECT, "datum_frame": 1},
        {**_MONO, **_IMAGE, "datum_frame": WHOLE},
    ),
    Row(
        "POST",
        "/calibration/detect_datum",
        {**_DETECT_STEREO, "datum_frame": 1},
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "GET",
        "/calibration/frame",
        {**_FLAT, "camera": 1, "idx": 1},
        {**_SOURCE, "camera": WHOLE, "idx": WHOLE, "format": PREVIEW_FORMAT},
    ),
    Row("POST", "/calibration/detect_views", _DETECT, _DETECT_FIELDS),
    Row(
        "POST",
        "/calibration/detect_views",
        _DETECT_STEREO,
        {"camera_pair": PAIR},
        "stereo",
    ),
    # The restore reads no image_type: it infers the type from the format.
    Row("POST", "/calibration/restore_detections", _RESTORE, _RESTORE_FIELDS),
    Row(
        "POST",
        "/calibration/restore_detections",
        _RESTORE_STEREO,
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "POST",
        "/calibration/snap_fiducial",
        {**_FLAT, "method": "planar", "camera": 1, "click_x": 1.0, "click_y": 1.0},
        {
            **_BOARD,
            "camera": WHOLE,
            "click_x": NUMBER,
            "click_y": NUMBER,
            "datum_frame": WHOLE,
        },
    ),
    Row(
        "POST",
        "/calibration/clicks/save",
        {**_DETECT, "datum_frame": 1, "clicks": {}, "detection_stamp": "s"},
        {
            **_DETECT_FIELDS,
            "datum_frame": WHOLE,
            "clicks": MAPPING,
            "origin_mm": POINT,
            "detection_stamp": TEXT,
        },
    ),
    Row(
        "POST",
        "/calibration/clicks/save",
        {**_DETECT_STEREO, "datum_frame": 1, "clicks": {}, "detection_stamp": "s"},
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "POST",
        "/calibration/generate_model",
        _GENERATE,
        {
            **_DETECT_FIELDS,
            "datum_frame": WHOLE,
            "dt": NUMBER,
            "no_figures": FLAG,
            "force_redetect": FLAG,
            "origin_mm": POINT,
        },
    ),
    Row(
        "POST",
        "/calibration/generate_model",
        _GENERATE_STEREO,
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "POST",
        "/calibration/scale_factor/generate",
        {
            **_FLAT,
            "camera": 1,
            "px_per_mm": 4.0,
            "origin_px": [30.0, 40.0],
            "x_dir": "right",
            "y_dir": "up",
            "dt": 0.5,
            "frame_idx": 1,
            "use_image": False,
            "no_figures": True,
            "image_format": FMT,
            "image_type": "standard",
        },
        {
            **_SOURCE,
            **_IMAGE,
            "camera": WHOLE,
            "px_per_mm": NUMBER,
            "origin_px": POINT,
            "x_dir": TEXT,
            "y_dir": TEXT,
            "dt": NUMBER,
            "frame_idx": WHOLE,
            "use_image": FLAG,
            "no_figures": FLAG,
            "origin_mm": POINT,
        },
    ),
    Row(
        "GET",
        "/calibration/model",
        {**_FLAT, "method": "planar", "camera": 1},
        {**_MONO, "model_type": MODEL_TYPE},
    ),
    Row(
        "GET",
        "/calibration/model",
        {**_FLAT, "method": "stereo", "camera_pair": "1,2"},
        {"camera_pair": PAIR, "model_type": STEREO_MODEL_TYPE},
        "stereo",
    ),
    Row(
        "GET",
        "/calibration/figures",
        {**_FLAT, "method": "planar", "camera": 1},
        {**_MONO, "joint": FLAG},
    ),
    Row(
        "GET",
        "/calibration/figures",
        {**_FLAT, "method": "stereo", "camera_pair": "1,2"},
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "GET",
        "/calibration/figure",
        {**_FLAT, "method": "planar", "camera": 1, "name": "a.png"},
        {**_MONO, "joint": FLAG},
    ),
    Row(
        "POST",
        "/calibration/global/save",
        {
            **_FLAT,
            "method": "planar",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "datum_physical": [0.0, 0.0],
        },
        {
            **_BOARD,
            **_PLANE,
            "datum_camera": WHOLE,
            "datum_pixel": POINT,
            "datum_physical": POINT,
            "overlap_pairs": LIST,
            "model_type": MODEL_TYPE,
        },
    ),
    Row(
        "POST",
        "/calibration/set_datum",
        {
            **_LOCATION,
            "base_path_idx": 0,
            "x": 1.0,
            "y": 2.0,
            "x_offset": 0.5,
            "y_offset": 0.5,
        },
        {
            "base_path_idx": WHOLE,
            "base_path": TEXT,
            "x": NUMBER,
            "y": NUMBER,
            "x_offset": NUMBER,
            "y_offset": NUMBER,
            "camera": WHOLE,
            "merged": FLAG,
            "is_uncalibrated": FLAG,
            "is_stereo": FLAG,
            "type_name": TEXT,
        },
    ),
    Row(
        "POST",
        "/calibration/apply",
        {
            **_FLAT,
            "method": "planar",
            "type_name": "instantaneous",
            "active_paths": [0],
        },
        {
            **_BOARD,
            **_PLANE,
            "stereo": STEREO,
            "interpolator": TEXT,
            "vector_glob": TEXT,
            "active_paths": WHOLE_LIST,
            "type_name": TEXT,
            "model_type": MODEL_TYPE,
            "dt": NUMBER,
        },
    ),
    Row(
        "POST",
        "/calibration/apply",
        {
            **_FLAT,
            "method": "planar",
            "uncalibrated_dir": "u",
            "calibrated_dir": "c",
            "camera": 1,
        },
        {"uncalibrated_dir": TEXT, "calibrated_dir": TEXT, "camera": WHOLE},
        "explicit",
    ),
    Row(
        "POST",
        "/calibration/apply",
        {
            **_FLAT,
            "method": "stereo",
            "type_name": "instantaneous",
            "camera_pair": [1, 2],
        },
        {"camera_pair": PAIR, "model_type": STEREO_MODEL_TYPE},
        "stereo",
    ),
    Row("GET", "/calibration/detect_views/status/<job_id>", {}),
    Row("GET", "/calibration/apply/status/<job_id>", {}),
    Row("POST", "/calibration/apply/cancel/<job_id>", {}),
    Row(
        "POST",
        "/calibration/joint/resolve_grid",
        {**_JOINT, "cached_only": True},
        {**_JOINT_FIELDS, "refresh": FLAG, "cached_only": FLAG},
    ),
    Row(
        "POST",
        "/calibration/joint/datum/save",
        {**_FLAT, "method": "planar", "clicks": None, "origin_mm": None},
        {**_BOARD, "clicks": MAPPING, "origin_mm": POINT},
    ),
    Row(
        "POST",
        "/calibration/joint/skip",
        {**_FLAT, "method": "planar", "camera": 2, "frame": 1, "skipped": True},
        {**_BOARD, "camera": WHOLE, "frame": WHOLE, "skipped": FLAG},
    ),
    Row(
        "POST",
        "/calibration/joint/pairing/save",
        {
            **_FLAT,
            "method": "planar",
            "a": {"camera": 1, "frame": 1, "clicks": _CLICKS},
            "b": {"camera": 2, "frame": 1, "clicks": _CLICKS},
        },
        {**_BOARD, "a": MAPPING, "b": MAPPING},
    ),
    Row(
        "POST",
        "/calibration/joint/pairing/remove",
        {**_FLAT, "method": "planar", "a": [1, 1], "b": [2, 1]},
        {**_BOARD, "a": IMAGE, "b": IMAGE},
    ),
    Row(
        "POST",
        "/calibration/joint/placement/save",
        {
            **_FLAT,
            "method": "planar",
            "camera": 2,
            "frame": 1,
            "clicks": _CLICKS,
            "index": [3, -2],
        },
        {
            **_BOARD,
            "camera": WHOLE,
            "frame": WHOLE,
            "clicks": MAPPING,
            "index": INDEX,
        },
    ),
    Row(
        "POST",
        "/calibration/joint/placement/remove",
        {**_FLAT, "method": "planar", "camera": 2, "frame": 1},
        {**_BOARD, "camera": WHOLE, "frame": WHOLE},
    ),
    Row(
        "POST",
        "/calibration/joint/generate",
        {**_FLAT, "method": "planar"},
        _BOARD,
    ),
    Row("GET", "/calibration/joint/generate/status/<job_id>", {}),
    Row(
        "GET",
        "/calibration/joint/model",
        {**_FLAT, "method": "planar"},
        {**_BOARD, "model_type": PLANAR_MODEL_TYPE, "cameras": WHOLE_LIST},
    ),
    Row(
        "GET",
        "/calibration/joint/model",
        {**_FLAT, "method": "planar", "model_type": "polynomial", "cameras": "1,2"},
        {"cameras": WHOLE_LIST},
        "polynomial",
    ),
    Row(
        "GET",
        "/calibration/self_cal/result",
        {**_SELF_CAL, "camera_pair": "1,2"},
        {**_BOARD, "camera_pair": PAIR, "model_type": STEREO_MODEL_TYPE},
    ),
    Row(
        "POST",
        "/calibration/self_cal/run",
        {
            **_SELF_CAL,
            "base_path_idx": 0,
            "n_images": 20,
            "window_size": 64,
            "overlap": 50.0,
            "apply_filters": True,
        },
        {
            **_BOARD,
            "camera_pair": PAIR,
            "model_type": STEREO_MODEL_TYPE,
            "base_path_idx": WHOLE,
            "n_images": WHOLE,
            "window_size": WHOLE,
            "overlap": NUMBER,
            "apply_filters": FLAG,
        },
    ),
    Row("GET", "/calibration/self_cal/status/<job_id>", {}),
    Row(
        "GET",
        "/calibration/self_cal/figure",
        {**_SELF_CAL, "camera_pair": "1,2", "name": "a.png"},
        {**_BOARD, "camera_pair": PAIR},
    ),
    Row(
        "POST",
        "/calibration/stepped/detect_sequence",
        {
            **_STEPPED,
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
            "image_format": FMT,
            "image_type": "standard",
        },
        {
            **_MONO,
            **_IMAGE,
            "start_frame_idx": WHOLE,
            "datum_frame_idx": WHOLE,
            "num_frames": WHOLE,
        },
    ),
    Row(
        "POST",
        "/calibration/stepped/detect_sequence",
        {
            **_STEPPED,
            "method": "stereo",
            "camera_pair": [1, 2],
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
        },
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row("GET", "/calibration/stepped/detect_sequence/status/<job_id>", {}),
    Row(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "detection_stamp": "s", "clicks": {}},
        {**_MONO, "detection_stamp": TEXT, "clicks": MAPPING, "origin_mm": POINT},
    ),
    Row(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "method": "stereo", "camera_pair": [1, 2], "clicks": {}},
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row("GET", "/calibration/stepped/restore_sequence", _STEPPED, _MONO),
    Row(
        "GET",
        "/calibration/stepped/restore_sequence",
        {**_STEPPED, "method": "stereo", "camera_pair": "1,2"},
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row(
        "GET",
        "/calibration/stepped/sequence_pose_detection",
        {"sequence_id": "s", "camera": 1, "frame_idx": 1},
        {"camera": WHOLE, "frame_idx": WHOLE},
    ),
    Row(
        "POST",
        "/calibration/stepped/snap_fiducial",
        {"sequence_id": "s", "camera": 1, "click_x": 1.0, "click_y": 1.0},
        {"sequence_id": TEXT, "camera": WHOLE, "click_x": NUMBER, "click_y": NUMBER},
    ),
    Row(
        "POST",
        "/calibration/stepped/generate_model",
        {**_STEPPED, "sequence_id": "s", "dt": 1.0, "no_figures": True},
        {
            **_MONO,
            "sequence_id": TEXT,
            "dt": NUMBER,
            "no_figures": FLAG,
            "origin_mm": POINT,
        },
    ),
    Row(
        "POST",
        "/calibration/stepped/generate_model",
        {
            **_STEPPED,
            "method": "stereo",
            "camera_pair": [1, 2],
            "dt": 1.0,
            "no_figures": True,
        },
        {"camera_pair": PAIR},
        "stereo",
    ),
    Row("GET", "/calibration/stepped/generate_model/status/<job_id>", {}),
]

# The fields a route does not read, by row label: each is refused by name whatever its
# value, never dropped unread. The stepped routes name their cameras by ``camera`` or
# ``camera_pair`` and their source by ``source_path_idx`` alone; the frame preview is
# encoded at one JPEG quality, which no request chooses.
_STEPPED_UNREAD = ("cameras", "source_idx")
# No multi-camera request names the datum or the links between images: the datum is the
# settings' Datum view and the links are the saved pairings. A generate reads everything
# else from the settings, as the CLI does.
_JOINT_UNREAD = ("datum_camera", "datum_view", "datum_frame", "global_grid")
_JOINT_GENERATE_UNREAD = (
    "cameras",
    "n_views",
    "frame_total",
    "image_format",
    "image_type",
    "model_type",
    "board_release",
    "dt",
)
UNREAD: Dict[str, Tuple[str, ...]] = {
    "GET /calibration/frame": ("quality",),
    "POST /calibration/joint/resolve_grid": _JOINT_UNREAD,
    "POST /calibration/joint/datum/save": _JOINT_UNREAD,
    "POST /calibration/joint/skip": _JOINT_UNREAD,
    "POST /calibration/joint/pairing/save": _JOINT_UNREAD,
    "POST /calibration/joint/pairing/remove": _JOINT_UNREAD,
    "POST /calibration/joint/placement/save": _JOINT_UNREAD,
    "POST /calibration/joint/placement/remove": _JOINT_UNREAD,
    "POST /calibration/joint/generate": _JOINT_UNREAD + _JOINT_GENERATE_UNREAD,
    "POST /calibration/restore_detections": ("image_type",),
    "POST /calibration/restore_detections stereo": ("image_type",),
    "POST /calibration/set_datum": ("run",),
    **{
        row.label: _STEPPED_UNREAD
        for row in ROWS
        if row.rule.startswith("/calibration/stepped/") and "<job_id>" not in row.rule
    },
}
_UNREAD_JSON: Tuple[Any, ...] = (1, "abc", [1], True)
_UNREAD_QUERY: Tuple[str, ...] = ("1", "abc")

_JOB_ID = "no-such-job"


class _JobReached(Exception):
    """Raised where a route would start a background job: every field it reads before
    the job was read."""


class _FakeConfig:
    """Two calibration sources and one PIV base path, as the routes read them."""

    camera_count = 2
    camera_numbers = [1, 2]
    num_frame_pairs = 1
    vector_format = "%05d.mat"

    def __init__(self, sources: List[Any], base_path: Any):
        self._sources = sources
        self.base_paths = [base_path]
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        if not 0 <= int(idx) < len(self._sources):
            raise CalibrationSourceError(
                CALIBRATION_SOURCE_OUT_OF_RANGE.format(
                    index=idx, count=len(self._sources)
                )
            )
        return self._sources[int(idx)]


@pytest.fixture(scope="module")
def renders():
    board = detector_board(dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0))
    return [
        render_board(board, size=SIZE, extent=EXTENT, tilt_deg=t, seed=70 + n).image
        for n, t in enumerate(TILTS)
    ]


@pytest.fixture
def backend(tmp_path, monkeypatch, renders):
    """Both calibration blueprints under ``/backend`` with the app's error handlers, on a
    flat dot-board source and a stepped-board source."""
    flat, stepped, piv = tmp_path / "flat", tmp_path / "stepped", tmp_path / "piv"
    for folder in (flat, stepped, piv):
        folder.mkdir()
    rig = {"camera": 1, "camera_pair": [1, 2], "dt": 1.0}
    image = {"image_format": FMT, "image_type": "standard"}
    cs.save_settings(
        flat,
        {
            "image": image,
            "board": dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0),
            "methods": {"planar": {"model_type": "pinhole"}},
            "rig": rig,
        },
    )
    cs.save_settings(stepped, {"image": image, "board": stepped_board(), "rig": rig})
    config = _FakeConfig([flat, stepped], piv)
    count = FrameCount(N_VIEWS, "files")

    def _job(*args, **kwargs):
        raise _JobReached

    for module in (V, S):
        monkeypatch.setattr(module, "get_config", lambda: config)
        monkeypatch.setattr(
            module, "get_calibration_frame_count", lambda cam, cfg, src: count
        )
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: 1)
    monkeypatch.setattr(
        V, "_load_one", lambda cam, frame, *a, **k: renders[int(frame) - 1]
    )
    monkeypatch.setattr(S, "_load_one", lambda cam, frame, *a, **k: renders[0])
    monkeypatch.setattr(job_manager, "create_job", _job)
    # The image check and the apply's dataset plan read the whole config; neither is
    # under test, so the check finds nothing and the plan selects no dataset.
    monkeypatch.setattr(V, "validate_calibration_images", lambda *a, **k: {"found": 0})
    monkeypatch.setattr(V.c2runio, "plan_apply_units", lambda *a, **k: [])
    return backend_client(V.calibration_bp, S.calibration_stepped_bp)


def _send(client, row: Row, request: Dict[str, Any]):
    path = row.rule.replace("<job_id>", _JOB_ID)
    if row.verb == "GET":
        return client.get(path, query_string=request)
    return client.post(path, json=request)


def _cases():
    for row in ROWS:
        bad = _QUERY_BAD if row.verb == "GET" else _JSON_BAD
        for name, kind in row.fields.items():
            for value in bad[kind]:
                yield pytest.param(row, name, value, id=f"{row.label}-{name}-{value!r}")


def _unread_cases():
    for row in ROWS:
        values = _UNREAD_QUERY if row.verb == "GET" else _UNREAD_JSON
        for name in UNREAD.get(row.label, ()):
            for value in values:
                yield pytest.param(row, name, value, id=f"{row.label}-{name}-{value!r}")


def test_every_calibration_route_has_a_row():
    """The table covers every route the calibration blueprints register, and names no
    route they do not."""
    app = backend_client(V.calibration_bp, S.calibration_stepped_bp).application
    mount = API_PREFIX.rstrip("/")
    registered = {
        (verb, rule.rule[len(mount) :])
        for rule in app.url_map.iter_rules()
        if rule.endpoint.startswith(("calibration.", "calibration_stepped."))
        for verb in rule.methods - {"HEAD", "OPTIONS"}
    }
    assert registered == {(row.verb, row.rule) for row in ROWS}


@pytest.mark.parametrize("row", ROWS, ids=[row.label for row in ROWS])
def test_each_row_request_is_answered_without_a_fault(backend, row):
    """The request each case corrupts is one the route answers in its own words (a job
    start is the stub's), so the field a case changes is the only thing wrong with it."""
    r = _send(backend, row, row.request)
    answer = r.get_json(silent=True)
    if r.status_code == 500:
        assert answer["error"] == "_JobReached: ", answer
    else:
        assert r.status_code in (200, 400, 404, 409, 410), answer


@pytest.mark.parametrize("row, name, value", list(_cases()))
def test_a_request_field_of_the_wrong_kind_is_refused_by_name(
    backend, row, name, value
):
    r = _send(backend, row, {**row.request, name: value})
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert name in answer["error"], answer
    assert repr(value) in answer["error"], answer


def test_a_frame_is_encoded_at_the_encoders_one_quality(backend, monkeypatch):
    """No caller chooses the preview's JPEG quality: the route passes none, so the
    encoder's one quality is used."""
    served = []

    def _encode(arr, img_format="png", **kwargs):
        served.append(kwargs)
        return ""

    monkeypatch.setattr(V, "numpy_to_base64", _encode)
    r = backend.get(
        "/calibration/frame",
        query_string={"camera": 1, "idx": 1, "source_path_idx": FLAT_SOURCE},
    )
    assert r.status_code == 200, r.get_json()
    assert served == [{}]


@pytest.mark.parametrize("value", [True, "abc", [1], 2.5])
def test_a_generate_with_cached_detections_refuses_a_frame_total_of_the_wrong_type(
    backend, monkeypatch, value
):
    """The cached view count stands in only for an auto-count that failed: a request
    ``frame_total`` of the wrong type is refused by name, never read as the count of the
    detections the sidecar holds."""
    cached = SimpleNamespace(
        detections={1: [None] * N_VIEWS},
        det_key="another set",
        image_size_by_cam={},
        clicks={},
        frame_inputs=lambda camera, frame: (None, None),
    )
    monkeypatch.setattr(V, "try_load_inputs", lambda model_dir: cached)
    r = backend.post(
        "/calibration/generate_model", json={**_GENERATE, "frame_total": value}
    )
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field="frame_total", minimum=1, value=value
    )


def test_the_unread_table_names_rows_of_the_table():
    assert set(UNREAD) <= {row.label for row in ROWS}


@pytest.mark.parametrize("row, name, value", list(_unread_cases()))
def test_a_field_the_route_does_not_read_is_refused_by_name(backend, row, name, value):
    """A field the route never reads is refused, never dropped: the caller learns the
    route did not act on it."""
    r = _send(backend, row, {**row.request, name: value})
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"].startswith(f"{name} is not read by this route"), answer
    assert repr(value) in answer["error"], answer


@pytest.mark.parametrize(
    "requested, served", [("png", "png"), ("jpeg", "jpeg"), (None, "jpeg")]
)
def test_a_frame_is_served_in_the_format_the_request_names(
    backend, monkeypatch, requested, served
):
    """The preview is encoded as the request's ``format`` (JPEG when it names none), and
    its MIME type says so."""
    encoded = []

    def _encode(arr, img_format="png", **kwargs):
        encoded.append(img_format)
        return ""

    monkeypatch.setattr(V, "numpy_to_base64", _encode)
    query = {"camera": 1, "idx": 1, "source_path_idx": FLAT_SOURCE}
    if requested is not None:
        query["format"] = requested

    r = backend.get("/calibration/frame", query_string=query)

    assert r.status_code == 200, r.get_json()
    assert encoded == [served]
    assert r.get_json()["mime_type"] == f"image/{served}"
