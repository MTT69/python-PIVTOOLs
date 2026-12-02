"""Folder picker routes, mounted under ``/backend``.

* ``GET /source_picker/roots`` - the drive rail;
* ``GET /source_picker/list?path=`` - one folder, grouped the way the Browse dialog
  shows it;
* ``GET /source_picker/complete?q=`` - folders and recordings matching a typed path;
* ``POST /source_picker/detect`` - the image settings a picked path implies.

The listing shapes are the TypedDicts of :mod:`.listing`. Errors answer
``{"success": false, "error": ...}`` with the real status, the envelope of
:mod:`pivtools_gui.errors`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Tuple

from flask import Blueprint, jsonify, request
from loguru import logger

from pivtools_core.config_schema import Issue, template_document, validate
from pivtools_core.image_handling.source_detection import detect_source
from pivtools_gui.errors import issue_json

from . import listing
from .listing import PickerError

source_picker_bp = Blueprint("source_picker", __name__)

# Where each detected field lands in config.yaml, as the Setup page writes a fill
# (the GUI's ``buildSetupPayload``): the source goes in as the first dataset. A
# calibration fill writes its image fields to the calibration settings file, which
# has no schema of its own, so the same config fields type them here.
FILL_CONFIG_KEYS: Dict[str, Tuple[str, str]] = {
    "source_path": ("paths", "source_paths"),
    "image_type": ("images", "image_type"),
    "image_format": ("images", "image_format"),
    "start_index": ("images", "start_index"),
    "use_camera_subfolders": ("images", "use_camera_subfolders"),
    "camera_subfolders": ("paths", "camera_subfolders"),
    "camera_count": ("paths", "camera_count"),
    "camera_numbers": ("paths", "camera_numbers"),
    "pairing_preset": ("images", "pairing_preset"),
}


def fill_issues(apply: Dict[str, Any]) -> List[Issue]:
    """Every config-schema problem in a detected fill, written over a fresh config.

    A fresh config passes the schema, so any issue comes from the fill itself.
    Whether the fill also agrees with the rest of the user's config is the save
    check's question, asked when the GUI writes it.
    """
    doc = template_document()
    for key, value in apply.items():
        section, name = FILL_CONFIG_KEYS[key]
        doc[section][name] = [value] if key == "source_path" else value
    return validate(doc)


@source_picker_bp.errorhandler(PickerError)
def _picker_error(exc: PickerError):
    return jsonify({"success": False, "error": str(exc)}), exc.status


@source_picker_bp.route("/source_picker/roots", methods=["GET"])
def get_roots():
    """``{"roots": Root[]}``: every drive (or ``/`` and ``/Volumes``), then Home."""
    return jsonify({"roots": listing.roots()})


@source_picker_bp.route("/source_picker/list", methods=["GET"])
def get_listing():
    """``FolderListing`` of the folder in ``?path=``."""
    return jsonify(listing.list_folder(request.args.get("path", "")))


@source_picker_bp.route("/source_picker/complete", methods=["GET"])
def get_completion():
    """``Completion`` for the text typed so far, in ``?q=``."""
    return jsonify(listing.complete(request.args.get("q", "")))


@source_picker_bp.route("/source_picker/detect", methods=["POST"])
def post_detect():
    """The image settings a picked path implies: ``SourceDetection`` as JSON.

    Body ``{"path": str, "calibration": bool}``. The answer is
    ``dataclasses.asdict`` of the detection, with ``recordings`` (filled when
    ``status`` is ``"choose"``) as ``RecordingRow`` objects. A fill the config
    schema refuses is a PIVTOOLs bug: it answers 500 with every issue, and nothing
    is offered for the GUI to write.
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise PickerError(
            'The request body must be a JSON object: {"path": ..., "calibration": ...}.',
            400,
        )
    raw, calibration = body.get("path"), body.get("calibration")
    if not isinstance(raw, str):
        raise PickerError("path must be a string.", 400)
    if not isinstance(calibration, bool):
        raise PickerError("calibration must be true or false.", 400)
    found = detect_source(listing.typed_path(raw), calibration=calibration)
    issues = fill_issues(found.apply)
    if issues:
        lines = "; ".join(str(issue) for issue in issues)
        logger.error("detected fill for {} fails the config schema: {}", raw, lines)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"The settings detected for {found.source_path} fail "
                    f"the config schema, which is a PIVTOOLs bug: {lines}",
                    "issues": [issue_json(issue) for issue in issues],
                }
            ),
            500,
        )
    answer = dataclasses.asdict(found)
    answer["recordings"] = [listing.recording_row(Path(p)) for p in found.recordings]
    return jsonify(answer)
