"""JSON error handlers for the Flask backend.

Every failure under ``/backend/`` must reach the browser as JSON. Without these
handlers an uncaught exception falls through to Werkzeug's HTML 500 page and the
frontend's ``res.json()`` dies with ``SyntaxError: Unexpected token '<'`` — the
real message never reaches the user.

Envelope: ``{"success": false, "error": "<message>"}`` with the real HTTP status.
Both keys are set so callers that test ``res.ok`` and callers that test
``data.success`` behave the same way.

A config the schema refuses adds ``status: "CONFIG_REFUSED"``, every issue as
``{path, message, hint}`` and the refusal ``text`` (equal to ``error``), so the
GUI can list the problems and tell a refused config from a dead backend: 400
when a change was refused (config.yaml is unchanged), 503 when config.yaml on
disk is refused (no route that reads the config can answer until it is fixed).

A calibration ``settings.yaml`` the sidecar schema refuses answers the same body
plus ``settings_file`` (the refused file's path): 400 when a save was refused
(the file is unchanged), 422 when the file on disk is refused (the calibration
routes of that source cannot answer until it is fixed; every other route can).

Paths outside ``/backend/`` are left to Flask's defaults so the SPA catch-all in
``app.py`` keeps serving ``index.html``.
"""

from __future__ import annotations

from typing import Dict

from flask import Flask, jsonify, request
from loguru import logger
from werkzeug.exceptions import HTTPException, InternalServerError

from pivtools_core.calibration_settings import (
    CalibrationSettingsError,
    CalibrationSettingsRefused,
)
from pivtools_core.config import (
    ActivePathsError,
    CalibrationSourceError,
    ConfigUpdateRefused,
    PairingStrideError,
)
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.image_handling.load_images import MaskError
from pivtools_core.image_handling.readers.pivraw_reader import PivrawError
from pivtools_core.image_handling.readers.set_reader import SetConfigError
from pivtools_core.run_errors import RunRefused
from pivtools_core.run_manifest import ManifestError, UnfinishedRunError
from pivtools_core.validation import ProcessingOptionError
from pivtools_gui.request_fields import RequestFieldRefused

API_PREFIX = "/backend/"
# Errors the user fixes in the configuration or the data: answered 400 with
# their own message (register_json_error_handlers).
BAD_INPUT_ERRORS = (
    ActivePathsError,
    CalibrationSettingsError,
    CalibrationSourceError,
    MaskError,
    ManifestError,
    PairingStrideError,
    PivrawError,
    ProcessingOptionError,
    RequestFieldRefused,
    RunRefused,
    SetConfigError,
    UnfinishedRunError,
)

CONFIG_REFUSED = "CONFIG_REFUSED"
"""``status`` of the body answering a config the schema refuses."""

REFUSED_CHANGE_STATUS = 400
"""A change the schema refuses: the request is at fault, config.yaml is unchanged."""

REFUSED_FILE_STATUS = 503
"""config.yaml on disk is refused: the backend cannot serve the config until the
user fixes the file. Not 409, which the run-import route answers for a conflict
the GUI offers to overwrite."""

REFUSED_SETTINGS_FILE_STATUS = 422
"""A calibration settings.yaml on disk is refused. Not 503: the rest of the backend
still answers, and the GUI reads every 503 CONFIG_REFUSED as config.yaml refused."""


def _is_api_request() -> bool:
    return request.path.startswith(API_PREFIX)


def issue_json(issue: Issue) -> Dict[str, str]:
    """One schema issue as the GUI reads it: ``{path, message, hint}``.

    Every response body that lists issues writes them through this.
    """
    return {"path": issue.path, "message": issue.message, "hint": issue.hint}


def register_json_error_handlers(app: Flask) -> None:
    """Attach the handlers to ``app``.

    ``HTTPException`` is registered first so ``abort()``, 404 and 405 keep their
    status code. An unset or blank calibration source is a configuration error the
    user fixes, so it is a 400 with its plain message. So is a calibration
    settings.yaml missing a value its reader needs (``CalibrationSettingsError``:
    no board chosen yet, an image format or type unset). So is a ``.pivraw`` run the
    reader refuses (a run that cannot be paired by trigger, or a pairing that does
    not suit it): the message names the camera and the reason. So are pairing
    strides the image type cannot be read with (``PairingStrideError``). So is
    a ``.set`` camera count or selection the recording cannot split or pair
    (``SetConfigError``, e.g. ``SetPairingError`` for a single-frame camera
    selected for A/B pairs). So is a pixel mask that cannot be used for its
    camera (``MaskError``: wrong size, or masking on with no readable mask
    file, or rectangular margins that leave no pixel unmasked). So is a dataset
    selection that names no real dataset (``ActivePathsError``). So is a PIV
    output folder a reader refuses because its run manifest says running or
    failed (``UnfinishedRunError``), a damaged run manifest
    (``ManifestError``), a PIV mode that is neither instantaneous nor ensemble
    (``ProcessingOptionError``; the processing options themselves are checked
    when config.yaml is read), an ensemble resume its output folders refuse
    (``RunRefused``; the Run PIV route answers a version change alone with its
    own 409 first), and a request field of the wrong type or out of its range
    that the route does not answer itself (``RequestFieldRefused``: the message
    names the field).
    A config the schema refuses (``ConfigRefused``, which a YAML syntax error is
    too) answers the CONFIG_REFUSED body: :data:`REFUSED_CHANGE_STATUS` for a
    refused change (``ConfigUpdateRefused``), :data:`REFUSED_FILE_STATUS` for a
    refused file. A refused calibration settings.yaml
    (``CalibrationSettingsRefused``) answers it with ``settings_file`` added:
    :data:`REFUSED_CHANGE_STATUS` for a refused save,
    :data:`REFUSED_SETTINGS_FILE_STATUS` for a refused file.
    Everything else becomes a 500 whose traceback goes to the loguru log, not to
    the browser.
    """

    @app.errorhandler(HTTPException)
    def _http(exc: HTTPException):
        if not _is_api_request():
            return exc
        return jsonify({"success": False, "error": exc.description}), exc.code

    def _bad_input(exc: Exception):
        if not _is_api_request():
            return InternalServerError(original_exception=exc)
        return jsonify({"success": False, "error": str(exc)}), 400

    for error_type in BAD_INPUT_ERRORS:
        app.register_error_handler(error_type, _bad_input)

    @app.errorhandler(ConfigRefused)
    def _config_refused(exc: ConfigRefused):
        if not _is_api_request():
            return InternalServerError(original_exception=exc)
        text = str(exc)
        body = {
            "success": False,
            "error": text,
            "status": CONFIG_REFUSED,
            "issues": [issue_json(issue) for issue in exc.issues],
            "text": text,
        }
        if isinstance(exc, CalibrationSettingsRefused):
            body["settings_file"] = str(exc.path)
            status = (
                REFUSED_CHANGE_STATUS
                if exc.unsaved_change
                else REFUSED_SETTINGS_FILE_STATUS
            )
        elif isinstance(exc, ConfigUpdateRefused):
            status = REFUSED_CHANGE_STATUS
        else:
            status = REFUSED_FILE_STATUS
        return jsonify(body), status

    @app.errorhandler(Exception)
    def _unhandled(exc: Exception):
        logger.exception("unhandled exception in {} {}", request.method, request.path)
        if not _is_api_request():
            return InternalServerError(original_exception=exc)
        return (
            jsonify({"success": False, "error": f"{type(exc).__name__}: {exc}"}),
            500,
        )
