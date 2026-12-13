"""GUI routes answer a refused config.yaml with the app's one refusal response.

A config.yaml the schema refuses raises ``ConfigRefused`` (a ``ValueError``) at
read. The app answers it from its JSON error handlers with the CONFIG_REFUSED body,
so the GUI can tell a refused file from a broken route. Read inside a route's own
broad ``except``, the refusal would instead come back as that route's envelope
(``{"exists": false}``, a 400 "validation error", a 500 "internal server error").

The blueprints whose routes read the config read it once before each route, so a
refused file raises before any route body. The checks, on the real app:

* every rule of every blueprint in ``app.url_map`` but the two listed in
  :data:`UNGATED_BLUEPRINTS` answers a refused file with the CONFIG_REFUSED body
  (the request carries no arguments: the refusal comes first), so a route or
  blueprint added later is covered;
* the job polls and cancels in :data:`EXEMPT_ENDPOINTS`, and only those, are not
  gated: on a refused file each still answers a live job, and an unknown one with
  its own 404;
* a valid config.yaml edited by hand into a refused one is refused by the next
  request;
* a CORS preflight to every such rule is still answered, so the browser goes on to
  send the request whose answer carries the refusal;
* a route that re-reads the config itself (``reload_config``,
  ``get_config(refresh=True)``) answers CONFIG_REFUSED when the file it re-reads
  has been refused since the read before the route.

Each case writes the config.yaml into a temporary working folder and clears the
cached ``Config``, so the real ``get_config`` reads it.

Usage:
    pytest unit-tests/test_gui_routes_propagate_config_refusal.py -v
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import pytest
from fixtures.configs import make_refused_test_config, make_test_config
from werkzeug.routing import Rule

import pivtools_gui.app as gui_app
from pivtools_gui import config_gate
from pivtools_gui.calibration import settings_gate
from pivtools_gui.calibration.app import views as calibration_views
from pivtools_gui.config_gate import answers_without_the_gate
from pivtools_gui.errors import CONFIG_REFUSED, REFUSED_FILE_STATUS
from pivtools_gui.services.job_manager import job_manager
from pivtools_gui.vector_statistics.app import views as statistics_views
from pivtools_gui.video_maker.app import views as video_views

# Blueprints that also check the requested source's calibration settings.yaml,
# after the config read (a refused config.yaml is answered first).
SETTINGS_GATED_BLUEPRINTS = frozenset({"calibration", "calibration_stepped"})

# The value the refused config.yaml carries, and the key the refusal names for it.
REFUSED_SETTING = {"images": {"num_images": None}}
REFUSED_KEY = "images.num_images"

# Blueprints with no config read before the route: the app's own routes
# (``app.py``), which read the config route by route, and the folder picker, which
# reads no config.yaml.
UNGATED_BLUEPRINTS = frozenset({"api", "source_picker"})

# The gated blueprints today. A new blueprint is gated by the tests below without
# being named here; this list only stops one from dropping out unseen.
GATED_BLUEPRINTS = frozenset(
    {
        "calibration",
        "calibration_stepped",
        "masking",
        "merging",
        "statistics",
        "transform",
        "vector_plot",
        "video_maker",
    }
)

# Routes not gated: job polls and cancels, which read no config. A job started on
# a valid file keeps running when the file is refused later; its poll is how the
# GUI learns how it ended, and its cancel must still stop it.
EXEMPT_ENDPOINTS = frozenset(
    {
        "calibration.apply_status",
        "calibration.apply_cancel",
        "calibration.detect_views_status",
        "calibration.joint_generate_status",
        "calibration.self_cal_status",
        "calibration_stepped.detect_sequence_status",
        "calibration_stepped.generate_model_status",
        "transform.transform_all_frames_status",
        "merging.merge_status",
        "statistics.get_statistics_status",
        "video_maker.get_video_batch_status",
        "video_maker.video_job_status",
        "video_maker.video_status",
        "video_maker.cancel_video",
    }
)

# Methods Flask answers itself (HEAD runs the GET view; OPTIONS is the preflight,
# checked on its own).
AUTOMATIC_METHODS = {"HEAD", "OPTIONS"}

# A URL variable's stand-in: the refusal is answered before the route reads it.
URL_VARIABLE = re.compile(r"<[^>]+>")


def _gated_blueprint_rules() -> List[Rule]:
    """The app's rules served by a blueprint outside :data:`UNGATED_BLUEPRINTS`,
    in URL order."""
    rules = []
    for rule in gui_app.app.url_map.iter_rules():
        blueprint, dot, _ = rule.endpoint.partition(".")
        if dot and blueprint not in UNGATED_BLUEPRINTS:
            rules.append(rule)
    return sorted(rules, key=lambda rule: (rule.rule, rule.endpoint))


RULES = _gated_blueprint_rules()
ROUTE_CALLS: List[Tuple[str, str]] = [
    (URL_VARIABLE.sub("1", rule.rule), method)
    for rule in RULES
    if rule.endpoint not in EXEMPT_ENDPOINTS
    for method in sorted(rule.methods - AUTOMATIC_METHODS)
]


def _refusal_answer(response) -> Tuple[int, Optional[str], List[str]]:
    """``(status code, body status, issue paths)`` of a response."""
    body = response.get_json(silent=True) or {}
    return (
        response.status_code,
        body.get("status"),
        [issue["path"] for issue in body.get("issues", [])],
    )


REFUSED_ANSWER = (REFUSED_FILE_STATUS, CONFIG_REFUSED, [REFUSED_KEY])


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The app's test client, run in ``tmp_path`` (no Config is cached at a
    test's start, ``conftest.no_cached_config``)."""
    monkeypatch.chdir(tmp_path)
    return gui_app.app.test_client()


def test_every_gated_blueprint_serves_routes() -> None:
    """Every blueprint gated today is in the rule list, and every exemption names a
    route that is in it."""
    served = {rule.endpoint.split(".", 1)[0] for rule in RULES}
    assert GATED_BLUEPRINTS <= served
    assert EXEMPT_ENDPOINTS <= {rule.endpoint for rule in RULES}


def test_every_gated_blueprint_registers_the_gates_read_before_the_route() -> None:
    """Each blueprint in the rule list has the gate's before-request read
    (``gate_blueprint``), not a hook of its own, and the calibration blueprints
    the settings.yaml check after it. A blueprint whose routes have no broad
    ``except`` today would answer the refusal without it, so only this check sees
    the read go missing."""
    served = {rule.endpoint.split(".", 1)[0] for rule in RULES}
    hooks = {
        name: [
            hook.__module__ for hook in gui_app.app.before_request_funcs.get(name, [])
        ]
        for name in served
    }
    assert hooks == {
        name: [config_gate.__name__]
        + ([settings_gate.__name__] if name in SETTINGS_GATED_BLUEPRINTS else [])
        for name in served
    }


def test_only_the_listed_routes_are_exempt() -> None:
    """No route skips the gate unless :data:`EXEMPT_ENDPOINTS` lists it."""
    exempt = {
        rule.endpoint
        for rule in RULES
        if answers_without_the_gate(gui_app.app.view_functions[rule.endpoint])
    }
    assert exempt == EXEMPT_ENDPOINTS


@pytest.mark.parametrize(("url", "method"), ROUTE_CALLS, ids=lambda v: str(v))
def test_a_refused_config_is_answered_before_the_route(
    url: str, method: str, client, tmp_path: Path
) -> None:
    """The route answers CONFIG_REFUSED, not its own envelope."""
    make_refused_test_config(tmp_path, None, REFUSED_SETTING)
    body = None if method == "GET" else {}
    response = client.open(url, method=method, json=body)
    assert _refusal_answer(response) == REFUSED_ANSWER, (
        f"{method} {url} answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )


@pytest.mark.parametrize("url", sorted({url for url, _ in ROUTE_CALLS}))
def test_a_cors_preflight_is_answered_on_a_refused_config(
    url: str, client, tmp_path: Path
) -> None:
    """The browser's preflight gets its 2xx, so the refusal reaches the GUI."""
    make_refused_test_config(tmp_path, None, REFUSED_SETTING)
    response = client.options(
        url,
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200, (
        f"OPTIONS {url} answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )


# The job type the exempt-route cases create: no route starts jobs of it.
TEST_JOB_TYPE = "refused_config_test"


class ExemptCall(NamedTuple):
    """An exempt route called for one job: method, URL and JSON body, each with
    ``{job}`` standing for the job id, and the module dict holding a running job's
    cancel event (cancel routes only)."""

    method: str
    url: str
    body: Optional[Dict[str, Any]] = None
    cancel_events: Optional[Dict[str, Any]] = None


def _poll(url: str) -> ExemptCall:
    return ExemptCall("GET", url)


EXEMPT_CALLS: Dict[str, ExemptCall] = {
    "calibration.apply_status": _poll("/backend/calibration/apply/status/{job}"),
    "calibration.apply_cancel": ExemptCall(
        "POST",
        "/backend/calibration/apply/cancel/{job}",
        cancel_events=calibration_views._apply_cancel_events,
    ),
    "calibration.detect_views_status": _poll(
        "/backend/calibration/detect_views/status/{job}"
    ),
    "calibration.joint_generate_status": _poll(
        "/backend/calibration/joint/generate/status/{job}"
    ),
    "calibration.self_cal_status": _poll("/backend/calibration/self_cal/status/{job}"),
    "calibration_stepped.detect_sequence_status": _poll(
        "/backend/calibration/stepped/detect_sequence/status/{job}"
    ),
    "calibration_stepped.generate_model_status": _poll(
        "/backend/calibration/stepped/generate_model/status/{job}"
    ),
    "transform.transform_all_frames_status": _poll(
        "/backend/plot/transform_all_frames/status/{job}"
    ),
    "merging.merge_status": _poll("/backend/merge_vectors/status/{job}"),
    "statistics.get_statistics_status": _poll("/backend/statistics/status/{job}"),
    "video_maker.get_video_batch_status": _poll("/backend/video/batch_status/{job}"),
    "video_maker.video_job_status": _poll("/backend/video/job/{job}"),
    "video_maker.video_status": _poll("/backend/video/video_status?job_id={job}"),
    "video_maker.cancel_video": ExemptCall(
        "POST",
        "/backend/video/cancel_video",
        {"job_id": "{job}"},
        cancel_events=video_views._cancel_events,
    ),
}


def test_every_exempt_route_has_a_call() -> None:
    assert set(EXEMPT_CALLS) == EXEMPT_ENDPOINTS


@pytest.fixture
def no_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty job store for the test; the shared one is restored after."""
    monkeypatch.setattr(job_manager, "_jobs", {})


def _call_exempt(client, call: ExemptCall, job_id: str):
    body = (
        None
        if call.body is None
        else {key: value.replace("{job}", job_id) for key, value in call.body.items()}
    )
    return client.open(call.url.replace("{job}", job_id), method=call.method, json=body)


@pytest.mark.parametrize("endpoint", sorted(EXEMPT_CALLS))
def test_an_exempt_route_answers_a_running_job_on_a_refused_config(
    endpoint: str, client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_jobs
) -> None:
    """A poll answers the job's status and a cancel stops the job, as on a valid
    file."""
    make_refused_test_config(tmp_path, None, REFUSED_SETTING)
    call = EXEMPT_CALLS[endpoint]
    job_id = job_manager.create_job(TEST_JOB_TYPE, status="running")
    cancel_event = threading.Event()
    if call.cancel_events is not None:
        monkeypatch.setitem(call.cancel_events, job_id, cancel_event)

    response = _call_exempt(client, call, job_id)
    body = response.get_json(silent=True) or {}
    assert response.status_code in (200, 202), (
        f"{call.method} {call.url} answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )
    if call.cancel_events is None:
        assert body.get("job_type") == TEST_JOB_TYPE
    else:
        assert cancel_event.is_set()


@pytest.mark.parametrize("endpoint", sorted(EXEMPT_CALLS))
def test_an_exempt_route_answers_an_unknown_job_with_its_404_on_a_refused_config(
    endpoint: str, client, tmp_path: Path, no_jobs
) -> None:
    """With no such job, the route's own not-found reply, not the refusal."""
    make_refused_test_config(tmp_path, None, REFUSED_SETTING)
    call = EXEMPT_CALLS[endpoint]
    response = _call_exempt(client, call, "no-such-job")
    assert response.status_code == 404, (
        f"{call.method} {call.url} answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )


def test_a_hand_edit_that_refuses_the_file_is_answered_by_the_next_request(
    client, tmp_path: Path
) -> None:
    """A valid config.yaml is read and cached; the user then edits it by hand into
    one the schema refuses while the GUI runs. The next request is refused, here by
    a route that answers the config's own faults by name (the valid config sets no
    calibration source, so its first answer names that)."""
    make_test_config(tmp_path)
    url = "/backend/calibration/figures?source_path_idx=0&camera=1"
    first = client.get(url)
    assert first.status_code == 400, first.get_json()
    assert first.get_json()["error"].startswith("No calibration source set yet")

    make_refused_test_config(tmp_path, None, REFUSED_SETTING)
    response = client.get(url)
    assert _refusal_answer(response) == REFUSED_ANSWER, (
        f"GET {url} after the hand edit answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )


class Reread(NamedTuple):
    """A route that re-reads the config itself: method, URL, JSON body, the module
    attribute it re-reads through, and whether a video file must exist first."""

    method: str
    url: str
    body: Optional[Dict[str, Any]]
    module: Any
    reader: str
    needs_video: bool = False


VIDEO_QUERY = "?base_path=/tmp/results&camera=1"

REREADS: Dict[str, Reread] = {
    "statistics calculate saving the requested statistics": Reread(
        "POST",
        "/backend/statistics/calculate",
        {"base_path_idx": 0, "requested_statistics": ["mean_velocity"]},
        statistics_views,
        "reload_config",
    ),
    "video list_videos": Reread(
        "GET",
        f"/backend/video/list_videos{VIDEO_QUERY}",
        None,
        video_views,
        "get_config",
    ),
    "video check_data_sources": Reread(
        "GET",
        f"/backend/video/check_data_sources{VIDEO_QUERY}",
        None,
        video_views,
        "get_config",
    ),
    "video available_variables": Reread(
        "GET",
        f"/backend/video/available_variables{VIDEO_QUERY}",
        None,
        video_views,
        "get_config",
    ),
    "video check_runs": Reread(
        "GET",
        f"/backend/video/check_runs{VIDEO_QUERY}",
        None,
        video_views,
        "get_config",
    ),
    "video download": Reread(
        "GET", "/backend/video/download", None, video_views, "get_config", True
    ),
    "video delete_video": Reread(
        "DELETE", "/backend/video/delete_video", {}, video_views, "get_config", True
    ),
    "video start_video": Reread(
        "POST", "/backend/video/start_video", {}, video_views, "get_config"
    ),
    "video start_batch": Reread(
        "POST", "/backend/video/start_batch", {}, video_views, "get_config"
    ),
}


@pytest.mark.parametrize("name", sorted(REREADS))
def test_a_config_refused_between_reads_is_answered_from_the_reread(
    name: str, client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file passes the read before the route and is refused when the route
    re-reads it (a backend save the schema refuses, or an edit in between)."""
    case = REREADS[name]
    make_test_config(tmp_path)
    real = getattr(case.module, case.reader)

    def _refused_then_reread(*args, **kwargs):
        if case.reader == "reload_config" or kwargs.get("refresh"):
            make_refused_test_config(tmp_path, None, REFUSED_SETTING)
        return real(*args, **kwargs)

    monkeypatch.setattr(case.module, case.reader, _refused_then_reread)
    body, query = case.body, None
    if case.needs_video:
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"")
        if case.method == "GET":
            query = {"path": str(video)}
        else:
            body = {**(body or {}), "path": str(video)}
    response = client.open(case.url, method=case.method, json=body, query_string=query)
    assert _refusal_answer(response) == REFUSED_ANSWER, (
        f"{case.method} {case.url} answered {response.status_code} "
        f"{response.get_data(as_text=True)[:300]!r}"
    )
