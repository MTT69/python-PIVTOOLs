"""Every field the detect, generate and scale-factor routes read from a request refuses a
wrong type by name.

Drives the real Flask handlers (the board resolved from the source's settings, as in the
app) on renders of a flat dot board; only ``get_config``, the frame count and image
loading are stubbed. For each field a route reads, each value of the wrong type is sent
in an otherwise valid request, and the answer must be a refusal (never a 500) whose
sentence names the field: a JSON body is the GUI's, and a value of the wrong type is a
caller error, never read as something else (``"false"`` as true, ``2.7`` as 2, ``true``
as 1).
"""

from __future__ import annotations

import pytest
from dot_board_render import render_board
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import dot_board, stepped_board
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.dot_board import detector_board

FMT = "cal_%03d.tif"
PITCH_MM = 10.0
SIZE = (1400, 1100)
EXTENT = {"A": (16, 12)}
TILTS = ((12.0, -15.0, 4.0), (-14.0, 10.0, -6.0), (6.0, 20.0, 9.0))
N_VIEWS = len(TILTS)


class _FakeConfig:
    camera_count = 2
    camera_numbers = [1, 2]

    def __init__(self, base):
        self._base = base
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        if int(idx) != 0:
            raise CalibrationSourceError(
                CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=idx, count=1)
            )
        return self._base


@pytest.fixture(scope="module")
def renders():
    board = detector_board(dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0))
    return [
        render_board(board, size=SIZE, extent=EXTENT, tilt_deg=t, seed=70 + n)
        for n, t in enumerate(TILTS)
    ]


@pytest.fixture
def client(tmp_path, monkeypatch, renders):
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0),
            "methods": {"planar": {"model_type": "pinhole"}},
            "rig": {"camera": 1, "camera_pair": [1, 2], "dt": 1.0},
        },
    )
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    # The detection pool's worker count is the machine's config knob: fixed here.
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, 2))
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: (
            renders[frame - 1].image
        ),
    )
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_VIEWS, "files"),
    )
    # Mounted as production mounts it, with the app's JSON error handlers: a field
    # refusal a route re-raises is answered 400 by name.
    return backend_client(V.calibration_bp)


# A valid request for each route: one field at a time is replaced by a wrong value.
_DETECT = {
    "method": "planar",
    "source_path_idx": 0,
    "camera": 1,
    "image_format": FMT,
    "image_type": "standard",
    "frame_total": N_VIEWS,
}
_DETECT_STEREO = {**_DETECT, "method": "stereo", "camera_pair": [1, 2]}
# A restore opens no image, so it reads no image_type.
_RESTORE = {k: v for k, v in _DETECT.items() if k != "image_type"}
_RESTORE_STEREO = {**_RESTORE, "method": "stereo", "camera_pair": [1, 2]}
_GENERATE = {**_DETECT, "dt": 1.0, "datum_frame": 1, "no_figures": True}
_GENERATE_STEREO = {**_DETECT_STEREO, "dt": 1.0, "datum_frame": 1, "no_figures": True}
_SCALE_FACTOR = {
    "source_path_idx": 0,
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
}

# Wrong values by the kind of field.
_NOT_WHOLE = ["abc", [1], {"n": 1}, True, 2.5]
_NOT_TEXT = [5, [1], {"s": "x"}, True]
_NOT_FLAG = ["false", 0, [True], {"b": True}]
_NOT_NUMBER = ["abc", [1], {"n": 1}, True]
_NOT_PAIR = [5, [1, "x"], [True, 2], {"a": 1}, [1.5, 2]]

_WHOLE = ("source_path_idx", "frame_total", "datum_frame", "frame_idx")
_TEXT = ("method", "image_format", "image_type", "x_dir", "y_dir")
_FLAG = ("no_figures", "force_redetect", "use_image")
_NUMBER = ("dt", "px_per_mm")
_KIND = {
    **dict.fromkeys(_WHOLE, _NOT_WHOLE),
    **dict.fromkeys(_TEXT, _NOT_TEXT),
    **dict.fromkeys(_FLAG, _NOT_FLAG),
    **dict.fromkeys(_NUMBER, _NOT_NUMBER),
    "camera": [[1], {"c": 1}, True, 2.5, "x"],
    "camera_pair": _NOT_PAIR,
    "origin_mm": ["abc", [1], True, [1, "x"]],
    "origin_px": ["abc", [1], True, [1, "x"]],
}

# Each route, the valid request, and the fields it reads from the request.
_ROUTES = {
    "detect_views": (
        "/calibration/detect_views",
        _DETECT,
        ("method", "source_path_idx", "camera", "image_format", "image_type")
        + ("frame_total",),
    ),
    "detect_views stereo": (
        "/calibration/detect_views",
        _DETECT_STEREO,
        ("camera_pair",),
    ),
    "generate_model": (
        "/calibration/generate_model",
        _GENERATE,
        ("method", "source_path_idx", "camera", "image_format", "image_type")
        + ("frame_total", "datum_frame", "dt", "no_figures", "force_redetect")
        + ("origin_mm",),
    ),
    "generate_model stereo": (
        "/calibration/generate_model",
        _GENERATE_STEREO,
        ("camera_pair", "force_redetect"),
    ),
    "scale_factor/generate": (
        "/calibration/scale_factor/generate",
        _SCALE_FACTOR,
        ("source_path_idx", "camera", "px_per_mm", "origin_px", "x_dir", "y_dir")
        + ("frame_idx", "origin_mm", "dt", "use_image", "no_figures")
        + ("image_format", "image_type"),
    ),
}

_CASES = [
    pytest.param(path, body, field, value, id=f"{name}-{field}-{value!r}")
    for name, (path, body, fields) in _ROUTES.items()
    for field in fields
    for value in _KIND[field]
]


@pytest.mark.parametrize("path, body, field, value", _CASES)
def test_a_field_of_the_wrong_type_is_refused_by_name(client, path, body, field, value):
    r = client.post(path, json={**body, field: value})
    answer = r.get_json()
    assert r.status_code in (200, 400), answer
    assert answer["success"] is False, answer
    assert field in answer["error"], answer


@pytest.mark.parametrize("name", list(_ROUTES))
def test_the_valid_request_each_case_starts_from_passes_every_field(client, name):
    """Each wrong value above is the only thing wrong with its request: the valid one is
    detected or saved, and a generate reaches the solve, which refuses the datum view
    because the board has no fiducials and the source no clicks."""
    path, body, _fields = _ROUTES[name]
    r = client.post(path, json=body)
    answer = r.get_json()
    assert r.status_code == 200, answer
    if path == "/calibration/generate_model":
        assert "datum view (view 1) was not detected" in answer["error"], answer
    else:
        assert answer["success"] is True, answer


# Routes that read the source index with no refusal of their own around it: a malformed
# one reaches the app's error handlers, which answer a field refusal as bad input.
_UNGUARDED_SOURCE_READS = [
    ("GET", "/calibration/frame", {"camera": 1, "idx": 1}),
    ("GET", "/calibration/joint/model", {}),
    ("POST", "/calibration/validate", {"camera": 1}),
    ("POST", "/calibration/snap_fiducial", {"camera": 1, "click_x": 1, "click_y": 1}),
]


@pytest.fixture
def backend(client, tmp_path, monkeypatch):
    """The calibration blueprints under ``/backend`` with the app's JSON error handlers,
    as production mounts them (``client`` stubs the config and the images; the stepped
    module reads its own config reference, stubbed the same)."""
    from pivtools_gui.calibration.app import stepped_views as S
    from pivtools_gui.calibration.app.stepped_views import calibration_stepped_bp
    from pivtools_gui.errors import register_json_error_handlers

    monkeypatch.setattr(S, "get_config", lambda: _FakeConfig(tmp_path))

    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    app.register_blueprint(calibration_stepped_bp, url_prefix="/backend")
    return app.test_client()


@pytest.mark.parametrize(
    "verb, path, rest",
    _UNGUARDED_SOURCE_READS,
    ids=[f"{v} {p}" for v, p, _ in _UNGUARDED_SOURCE_READS],
)
def test_a_field_refusal_no_route_answers_is_bad_input_not_a_server_error(
    backend, verb, path, rest
):
    """A request field of the wrong type is the caller's error wherever it is read: the
    answer is a 400 naming the field, never a 500."""
    request = {**rest, "source_path_idx": "abc"}
    if verb == "GET":
        r = backend.get("/backend" + path, query_string=request)
    else:
        r = backend.post("/backend" + path, json=request)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field="source_path_idx", minimum=0, value="abc"
    ), answer


# Routes that answer "nothing saved" when the source is not set: a malformed source index
# is refused by name, never answered as nothing saved. Each with the rest of its answer.
_NOTHING_SAVED_ROUTES = [
    ("GET", "/calibration/model", {"method": "planar", "camera": 1}, 400, {}),
    ("GET", "/calibration/joint/model", {"method": "planar"}, 400, {}),
    (
        "POST",
        "/calibration/restore_detections",
        {"method": "planar", "camera": 1},
        400,
        {},
    ),
    # A stereo request naming no pair reads the pair from the source's settings: the
    # malformed index is the fault, not the missing pair.
    ("GET", "/calibration/stepped/restore_sequence", {"method": "stereo"}, 400, {}),
]


@pytest.mark.parametrize(
    "verb, path, rest, status, answer_rest",
    _NOTHING_SAVED_ROUTES,
    ids=[f"{r[0]} {r[1]}" for r in _NOTHING_SAVED_ROUTES],
)
def test_a_malformed_source_index_is_refused_not_answered_as_nothing_saved(
    backend, verb, path, rest, status, answer_rest
):
    request = {**rest, "source_path_idx": "abc"}
    if verb == "GET":
        r = backend.get("/backend" + path, query_string=request)
    else:
        r = backend.post("/backend" + path, json=request)
    answer = r.get_json()
    assert r.status_code == status, answer
    assert answer["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field="source_path_idx", minimum=0, value="abc"
    ), answer
    assert {k: answer[k] for k in answer_rest} == answer_rest


_ABSENT = object()
_SNAP_ROUTES = ("/calibration/snap_fiducial", "/calibration/stepped/snap_fiducial")
_CLICK_REQUIRED = "{field} is required: the pixel position of the click"
_CLICK_REFUSED = "{field} must be a pixel position (a finite number), got {value!r}"


@pytest.mark.parametrize(
    "value, error",
    [
        (_ABSENT, _CLICK_REQUIRED),
        (None, _CLICK_REQUIRED),
        ("abc", _CLICK_REFUSED),
        ("12.5", _CLICK_REFUSED),
        (True, _CLICK_REFUSED),
        ([12.5], _CLICK_REFUSED),
    ],
    ids=["absent", "null", "text", "numeric text", "true", "list"],
)
@pytest.mark.parametrize("field", ["click_x", "click_y"])
@pytest.mark.parametrize("path", _SNAP_ROUTES)
def test_a_snap_click_that_is_not_a_pixel_position_is_refused_by_name(
    backend, path, field, value, error
):
    """A snap request carries the click it snaps: none, or one that is not a number, is
    refused naming the coordinate, never snapped at pixel 0 or read as 1."""
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "sequence_id": "s",
        "click_x": 12.5,
        "click_y": 20.5,
    }
    if value is _ABSENT:
        del body[field]
    else:
        body[field] = value
    r = backend.post("/backend" + path, json=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error.format(field=field, value=value), answer


_WHOLE_REQUIRED = "{field} is required: a whole number from 1"
_WHOLE_FROM_1 = "{field} must be a whole number from 1, got {value!r}"
_SEQUENCE = {
    "method": "planar",
    "camera": 1,
    "source_path_idx": 0,
    "start_frame_idx": 1,
    "datum_frame_idx": 1,
    "image_format": FMT,
    "image_type": "standard",
}
_SEQUENCE_CASES = [
    *(
        (field, value, error)
        for field in ("start_frame_idx", "datum_frame_idx")
        for value, error in [
            (_ABSENT, _WHOLE_REQUIRED),
            (None, _WHOLE_REQUIRED),
            ("abc", _WHOLE_FROM_1),
            (True, _WHOLE_FROM_1),
            (1.5, _WHOLE_FROM_1),
            (0, _WHOLE_FROM_1),
            ([1], _WHOLE_FROM_1),
        ]
    ),
    *(("num_frames", v, _WHOLE_FROM_1) for v in ("abc", True, 1.5, 0, [2])),
]


class _JobReached(Exception):
    """Raised where the sequence job would start: every field before it was read."""


@pytest.fixture
def stepped_backend(backend, tmp_path, monkeypatch):
    """``backend`` on a source whose settings draw a stepped board, the job never run."""
    from pivtools_gui.calibration.app import stepped_views as S

    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": stepped_board(),
            "rig": {"camera": 1, "camera_pair": [1, 2], "dt": 1.0},
        },
    )

    def _reached(*args, **kwargs):
        raise _JobReached

    monkeypatch.setattr(
        S,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_VIEWS, "files"),
    )
    monkeypatch.setattr(S.job_manager, "create_job", _reached)
    return backend


def test_the_valid_sequence_request_each_case_starts_from_reaches_the_job(
    stepped_backend,
):
    r = stepped_backend.post(
        "/backend/calibration/stepped/detect_sequence", json=_SEQUENCE
    )
    assert r.get_json()["error"] == "_JobReached: ", r.get_json()


@pytest.mark.parametrize("cameras", ["abc", [2], [1, 2]])
def test_a_stepped_sequence_refuses_a_camera_list_by_name(
    stepped_backend, monkeypatch, cameras
):
    """The method and its camera (or pair) decide the cameras: a ``cameras`` list,
    which no tab sends, is refused by name before any frame is counted, never dropped
    while the route detects another camera."""
    from pivtools_gui.calibration.app import stepped_views as S

    counted = []

    def _count(cam, cfg, src):
        counted.append(cam)
        return FrameCount(N_VIEWS, "files")

    monkeypatch.setattr(S, "get_calibration_frame_count", _count)
    r = stepped_backend.post(
        "/backend/calibration/stepped/detect_sequence",
        json={**_SEQUENCE, "cameras": cameras},
    )
    assert r.status_code == 400, r.get_json()
    assert r.get_json()["error"] == V.FIELD_NOT_READ.format(
        field="cameras", why=S.STEPPED_CAMERAS_NOT_READ, value=cameras
    )
    assert counted == []


@pytest.mark.parametrize(
    "field, value, error",
    _SEQUENCE_CASES,
    ids=[f"{f}-{'absent' if v is _ABSENT else repr(v)}" for f, v, _ in _SEQUENCE_CASES],
)
def test_a_stepped_sequence_frame_field_of_the_wrong_type_is_refused_by_name(
    stepped_backend, field, value, error
):
    """The tab sends the first pose and the datum pose it shows: a frame number that is
    missing, or that is not a whole frame number from 1, is refused by name, never read
    as frame 1."""
    body = dict(_SEQUENCE)
    if value is _ABSENT:
        del body[field]
    else:
        body[field] = value
    r = stepped_backend.post("/backend/calibration/stepped/detect_sequence", json=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error.format(field=field, value=value), answer


@pytest.mark.parametrize(
    "value, error",
    [
        (_ABSENT, _WHOLE_REQUIRED),
        ("", _WHOLE_REQUIRED),
        ("abc", _WHOLE_FROM_1),
        ("1.5", _WHOLE_FROM_1),
        ("0", _WHOLE_FROM_1),
    ],
    ids=["absent", "blank", "text", "fraction", "zero"],
)
def test_a_pose_request_naming_no_frame_is_refused_by_name(backend, value, error):
    """A pose is fetched by its frame number: none is refused, never read as frame 0."""
    query = {"sequence_id": "s", "camera": 1}
    if value is not _ABSENT:
        query["frame_idx"] = value
    r = backend.get(
        "/backend/calibration/stepped/sequence_pose_detection", query_string=query
    )
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error.format(field="frame_idx", value=value), answer


_PLANAR_FIGURE = {
    "method": "planar",
    "camera": 1,
    "source_path_idx": 0,
    "name": "a.png",
}
_SELF_CAL_FIGURE = {
    "method": "stereo",
    "camera_pair": "1,2",
    "source_path_idx": 0,
    "name": "a.png",
}
# Each figure route, the query naming a model, and the rest of its refusal's answer.
_FIGURE_ROUTES = [
    ("/calibration/figures", _PLANAR_FIGURE, {"exists": False, "figures": []}),
    ("/calibration/figure", _PLANAR_FIGURE, {}),
    ("/calibration/self_cal/figure", _SELF_CAL_FIGURE, {}),
]
# Each fault: what it changes in the query, and the sentence it is refused with.
_FIGURE_FAULTS = {
    "not a method": (
        {"method": "nonsense"},
        lambda: V.METHOD_REFUSED.format(
            allowed=", ".join(V.CALIBRATION_ACTIVE_METHODS), value="nonsense"
        ),
    ),
    "board named": ({"board": "x"}, lambda: V.REQUEST_BOARD_REFUSED.format(board="x")),
    "no board chosen": (None, lambda: cs.NO_BOARD_MESSAGE),
    "source index": (
        {"source_path_idx": "abc"},
        lambda: V.WHOLE_NUMBER_REFUSED.format(
            field="source_path_idx", minimum=0, value="abc"
        ),
    ),
}


@pytest.mark.parametrize("fault", list(_FIGURE_FAULTS))
@pytest.mark.parametrize(
    "path, query, rest", _FIGURE_ROUTES, ids=[r[0] for r in _FIGURE_ROUTES]
)
def test_a_figure_request_naming_no_model_is_refused_by_name(
    backend, tmp_path, path, query, rest, fault
):
    """A figure request whose method, board or source names no model is refused by name,
    never answered as a model with no figures or as a source not configured."""
    change, expected = _FIGURE_FAULTS[fault]
    if change is None:
        # A settings file with no board is the settings' to fix: the app answers it
        # (CalibrationSettingsError), never the route's figure envelope.
        cs.save_settings(tmp_path, {"board": None})
        change = {}
        rest = {"success": False}
    r = backend.get("/backend" + path, query_string={**query, **change})
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == expected(), answer
    assert {k: answer[k] for k in rest} == rest


_SOURCE_REQUIRED = (
    "source_path_idx is required: the request names no calibration source"
)
# Each route that reads the calibration source, with a request naming everything but it.
_SOURCE_READERS = [
    ("GET", "/calibration/frame", {"camera": 1, "idx": 1}),
    ("GET", "/calibration/model", {"method": "planar", "camera": 1}),
    ("GET", "/calibration/figures", {"method": "planar", "camera": 1}),
    ("GET", "/calibration/settings", {}),
    ("GET", "/calibration/joint/model", {"method": "planar"}),
    ("POST", "/calibration/joint/resolve_grid", {"method": "planar"}),
    (
        "POST",
        "/calibration/joint/datum/save",
        {"method": "planar", "clicks": None, "origin_mm": None},
    ),
    (
        "POST",
        "/calibration/joint/skip",
        {"method": "planar", "camera": 1, "frame": 1, "skipped": True},
    ),
    (
        "POST",
        "/calibration/joint/pairing/remove",
        {"method": "planar", "a": [1, 1], "b": [2, 1]},
    ),
    ("POST", "/calibration/joint/generate", {"method": "planar"}),
    ("GET", "/calibration/self_cal/result", {"method": "stereo", "camera_pair": "1,2"}),
    ("POST", "/calibration/validate", {"camera": 1}),
    ("POST", "/calibration/detect_datum", {"method": "planar", "camera": 1}),
    ("POST", "/calibration/detect_views", {**_DETECT}),
    ("POST", "/calibration/restore_detections", {"method": "planar", "camera": 1}),
    ("POST", "/calibration/snap_fiducial", {"camera": 1, "click_x": 1, "click_y": 1}),
    ("POST", "/calibration/generate_model", {**_GENERATE}),
    ("POST", "/calibration/scale_factor/generate", {**_SCALE_FACTOR}),
    (
        "POST",
        "/calibration/global/save",
        {
            "method": "planar",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "datum_physical": [0.0, 0.0],
        },
    ),
    ("POST", "/calibration/stepped/detect_sequence", {**_SEQUENCE}),
    ("GET", "/calibration/stepped/restore_sequence", {"method": "planar", "camera": 1}),
    ("POST", "/calibration/stepped/generate_model", {"method": "planar", "camera": 1}),
    (
        "POST",
        "/calibration/stepped/inputs/save",
        {"method": "planar", "camera": 1, "origin_mm": [0.0, 0.0]},
    ),
]


@pytest.mark.parametrize(
    "verb, path, rest", _SOURCE_READERS, ids=[f"{v} {p}" for v, p, _ in _SOURCE_READERS]
)
def test_a_request_naming_no_source_is_refused_by_name(backend, verb, path, rest):
    """Every tab names the calibration source it shows: a request naming none is refused
    by name, never read as the config's source."""
    request = {k: v for k, v in rest.items() if k != "source_path_idx"}
    if verb == "GET":
        r = backend.get("/backend" + path, query_string=request)
    else:
        r = backend.post("/backend" + path, json=request)
    answer = r.get_json()
    assert r.status_code in (200, 400), answer
    assert _SOURCE_REQUIRED in answer["error"], answer


_OUT_OF_RANGE = CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=5, count=1)


@pytest.mark.parametrize(
    "verb, path, rest", _SOURCE_READERS, ids=[f"{v} {p}" for v, p, _ in _SOURCE_READERS]
)
def test_a_source_index_past_the_source_list_is_refused_naming_the_source(
    backend, verb, path, rest
):
    """A source index the config lists no source at is refused in the config's own words,
    never answered as no model saved or as a model that cannot be used."""
    request = {**rest, "source_path_idx": 5}
    if verb == "GET":
        r = backend.get("/backend" + path, query_string=request)
    else:
        r = backend.post("/backend" + path, json=request)
    answer = r.get_json()
    assert r.status_code in (200, 400, 404), answer
    assert _OUT_OF_RANGE in answer["error"], answer


# A request field refusal on a route that answered it 200 ("nothing saved", "not saved"):
# each with the request and the sentence it is refused with.
_FIELD_REFUSALS = [
    (
        "POST",
        "/calibration/stepped/inputs/save",
        {"method": "planar", "camera": 1, "clicks": {}},
        lambda: _SOURCE_REQUIRED,
    ),
    (
        "POST",
        "/calibration/stepped/inputs/save",
        {"method": "planar", "camera": 1, "clicks": {}, "source_path_idx": 5},
        lambda: _OUT_OF_RANGE,
    ),
    (
        "POST",
        "/calibration/restore_detections",
        {**_RESTORE, "stereo": "maybe"},
        lambda: V.STEREO_FLAG_MALFORMED.format(flag="maybe"),
    ),
    (
        "POST",
        "/calibration/restore_detections",
        {**_RESTORE_STEREO, "camera_pair": "1,2,3"},
        lambda: V.CAMERA_PAIR_NOT_TWO.format(pair=["1", "2", "3"]),
    ),
    (
        "POST",
        "/calibration/restore_detections",
        {**_RESTORE, "frame_total": "abc"},
        lambda: _WHOLE_FROM_1.format(field="frame_total", value="abc"),
    ),
    (
        "GET",
        "/calibration/model",
        {"method": "stereo", "source_path_idx": 0, "camera_pair": "1,2,3"},
        lambda: V.CAMERA_PAIR_NOT_TWO.format(pair=["1", "2", "3"]),
    ),
    (
        "POST",
        "/calibration/global/save",
        {
            "method": "planar",
            "source_path_idx": "abc",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "datum_physical": [0.0, 0.0],
        },
        lambda: V.WHOLE_NUMBER_REFUSED.format(
            field="source_path_idx", minimum=0, value="abc"
        ),
    ),
    (
        "POST",
        "/calibration/joint/datum/save",
        {"method": "planar", "clicks": None, "origin_mm": None},
        lambda: _SOURCE_REQUIRED,
    ),
    (
        "POST",
        "/calibration/joint/datum/save",
        {"method": "planar", "source_path_idx": 5, "clicks": None, "origin_mm": None},
        lambda: _OUT_OF_RANGE,
    ),
    (
        "POST",
        "/calibration/joint/datum/save",
        {"method": 3, "source_path_idx": 0, "clicks": None, "origin_mm": None},
        lambda: V.TEXT_REFUSED.format(field="method", value=3),
    ),
]


@pytest.mark.parametrize(
    "verb, path, request_body, error",
    _FIELD_REFUSALS,
    ids=[f"{v} {p} {i}" for i, (v, p, _, _) in enumerate(_FIELD_REFUSALS)],
)
def test_a_request_field_refusal_answers_400_on_every_route(
    backend, verb, path, request_body, error
):
    """A request field the backend cannot read is the caller's error, answered 400 by
    name on every route: never a 200 "nothing saved" or "not saved" beside it."""
    if verb == "GET":
        r = backend.get("/backend" + path, query_string=request_body)
    else:
        r = backend.post("/backend" + path, json=request_body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error(), answer


@pytest.mark.parametrize(
    "value, error",
    [
        (_ABSENT, _WHOLE_REQUIRED),
        ("", _WHOLE_REQUIRED),
        ("abc", _WHOLE_FROM_1),
        ("1.5", _WHOLE_FROM_1),
        ("0", _WHOLE_FROM_1),
        ("-2", _WHOLE_FROM_1),
    ],
    ids=["absent", "blank", "text", "fraction", "zero", "negative"],
)
def test_a_frame_request_naming_no_frame_is_refused_by_name(
    backend, monkeypatch, value, error
):
    """The viewer fetches the frame it shows: a frame number that is missing or not a
    whole number from 1 is refused by name, never served as frame 1 or read before
    the first frame."""
    monkeypatch.setattr(V, "_load_one", lambda *a, **k: pytest.fail("a frame was read"))
    query = {"camera": 1, "source_path_idx": 0}
    if value is not _ABSENT:
        query["idx"] = value
    r = backend.get("/backend/calibration/frame", query_string=query)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error.format(field="idx", value=value), answer


def test_a_frame_request_serves_the_frame_it_names(backend):
    r = backend.get(
        "/backend/calibration/frame",
        query_string={"camera": 1, "source_path_idx": 0, "idx": "2"},
    )
    answer = r.get_json()
    assert r.status_code == 200, answer
    assert answer["current_idx"] == 2


_JOINT_FLAG_MALFORMED = "joint must be true/false or 1/0, got {flag!r}"


@pytest.mark.parametrize("flag", ["yes", "2", "maybe", "TRUE"])
@pytest.mark.parametrize("path", ["/calibration/figures", "/calibration/figure"])
def test_a_figure_request_joint_flag_that_is_not_a_flag_is_refused_by_name(
    backend, path, flag
):
    """A ``joint`` flag that is neither true nor false is refused by name, never read as
    a mono model's figures."""
    r = backend.get("/backend" + path, query_string={**_PLANAR_FIGURE, "joint": flag})
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == _JOINT_FLAG_MALFORMED.format(flag=flag), answer


@pytest.mark.parametrize(
    "flag, model_dir",
    [
        ("1", "joint"),
        ("true", "joint"),
        ("0", "mono"),
        ("false", "mono"),
        (None, "mono"),
    ],
)
def test_a_figure_request_joint_flag_chooses_the_joint_or_the_mono_model(
    backend, tmp_path, flag, model_dir
):
    query = {k: v for k, v in _PLANAR_FIGURE.items() if k != "name"}
    if flag is not None:
        query["joint"] = flag
    r = backend.get("/backend/calibration/figures", query_string=query)
    answer = r.get_json()
    assert r.status_code == 200, answer
    expected = (
        V.rec.joint_model_dir_for_source(tmp_path, "dotboard")
        if model_dir == "joint"
        else V.rec.mono_model_dir_for_source(tmp_path, 1, "dotboard")
    )
    assert answer["dir"] == str(expected.parent / "figures"), answer
