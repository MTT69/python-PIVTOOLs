"""Check the request's calibration settings.yaml before a calibration route runs.

A settings.yaml the sidecar schema refuses raises ``CalibrationSettingsRefused``
(a ``ValueError``) when it is read. Read inside a route, it is caught by whichever
broad ``except`` the read sits in and answered with that route's own envelope.
Checked here first, it raises before any route body runs and reaches the app's
JSON error handlers, which answer the CONFIG_REFUSED body naming the file.

The source checked is the one the blueprint's routes resolve, by the blueprint's
own resolver over the request's parameters (the query string over the JSON
body). A source the resolver cannot name (a request naming none, an index out
of range, a config with no sources: :data:`UNRESOLVED_SOURCE`) is left to the
route, which reports it in its own words; a refused config.yaml the resolver
meets is the app's answer from here. A route that reads no source (a stepped
pose fetch or snap, which read their cached sequence) names none and so is not
gated on any source. A file the
route reads for another source (a stepped sequence's own source), or one edited
into a refused one while the route runs, raises at the route's read instead.

Each calibration blueprint calls :func:`gate_settings` once, after its config
gate. A route marked with
:func:`pivtools_gui.config_gate.answers_on_a_refused_config` (a job's poll and
its cancel) reads no settings and is not gated here either. A route marked with
:func:`answers_on_a_refused_settings_file` (Reset settings, which exists to clear
a refused file) passes this gate and still passes the config gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

from flask import Blueprint, current_app, request

from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError
from pivtools_gui.config_gate import PREFLIGHT_METHOD, answers_without_the_gate
from pivtools_gui.request_fields import RequestFieldRefused

# What a resolver raises for a source the request cannot name, each left to the route to
# report in its own words: a request index that is missing or not a whole number from 0
# (RequestFieldRefused), and an index the config does not list or a config with no
# sources (CalibrationSourceError). A config.yaml the schema refuses (ConfigRefused) is
# not among them: raised from the gate, it is answered by the app as the route would
# answer it. Any other error is a fault of the resolver, answered 500.
UNRESOLVED_SOURCE = (RequestFieldRefused, CalibrationSourceError)

_PAST_THE_GATE_ATTRIBUTE = "answers_on_a_refused_settings_file"

ViewFunction = TypeVar("ViewFunction", bound=Callable[..., object])


def answers_on_a_refused_settings_file(view: ViewFunction) -> ViewFunction:
    """Mark a calibration route to run while the source's settings.yaml is refused.

    For the one route whose job is to clear a refused file; it reads the file
    itself. Place it under the route decorator.
    """
    setattr(view, _PAST_THE_GATE_ATTRIBUTE, True)
    return view


def _request_parameters() -> Dict[str, Any]:
    """The request's parameters: its JSON body's keys, overlaid by the query string."""
    body = request.get_json(force=True, silent=True)
    parameters = dict(body) if isinstance(body, dict) else {}
    parameters.update(request.args.to_dict())
    return parameters


def _requested_source(
    resolve_source: Callable[[Dict[str, Any]], Path],
) -> Optional[Path]:
    """The calibration source the request's route will read, or None when unnamed."""
    try:
        return resolve_source(_request_parameters())
    except UNRESOLVED_SOURCE:
        return None


def gate_settings(
    blueprint: Blueprint, resolve_source: Callable[[Dict[str, Any]], Path]
) -> None:
    """Check the requested source's settings.yaml before each route of ``blueprint``.

    Exempt: a CORS preflight, and a route marked with
    :func:`~pivtools_gui.config_gate.answers_on_a_refused_config`. A source with
    no settings.yaml passes: the routes seed or report one themselves.

    Parameters
    ----------
    blueprint : Blueprint
        The calibration blueprint to gate, after its config gate.
    resolve_source : callable
        The blueprint's own source resolution, given the request's parameters as
        a mapping: the calibration source directory its routes read.

    Raises (from the hook)
    ----------------------
    CalibrationSettingsRefused
        The settings.yaml of the requested source fails the sidecar schema.
    """

    def check_settings_before_the_route() -> None:
        if request.method == PREFLIGHT_METHOD:
            return
        view = current_app.view_functions[request.endpoint]
        if answers_without_the_gate(view):
            return
        if getattr(view, _PAST_THE_GATE_ATTRIBUTE, False) is True:
            return
        source = _requested_source(resolve_source)
        if source is not None:
            cs.read_stored_settings(source)

    blueprint.before_request(check_settings_before_the_route)
