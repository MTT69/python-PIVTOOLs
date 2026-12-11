"""Shipped calibration-board presets: read-only drawings of commercial dot boards.

Each preset is one YAML file in this folder, named ``<id>.yaml`` and checked against
:mod:`pivtools_core.config_schema.board_preset`. Picking a preset copies the whole
file into the calibration source's ``settings.yaml`` ``board`` block
(:func:`preset_board`), so a calibration keeps the drawing it was made with even if a
later PIVTOOLs ships a corrected one. The dot detector takes the loaded mapping as its
``board`` input unchanged.

The geometry of each shipped drawing (pitch, step, lattice offsets, fiducial
positions, missing marks) was checked against DaVis's world positions for the same
plates to 0.0000 mm, except the Type 7. Its front face was checked against our own images
of the plate with a steel rule beside it; its back face is as DaVis's plate file has it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

from pivtools_core.config_schema.board_preset import preset_problems
from pivtools_core.config_schema.calibration_sidecar import PRESET_BOARD_KIND

__all__ = [
    "PRESETS_DIR",
    "SHIPPED_PRESETS",
    "BoardPresetError",
    "list_presets",
    "load_preset",
    "preset_board",
    "preset_problems",
]

PRESETS_DIR = Path(__file__).resolve().parent
"""The folder holding the preset files (package data)."""

SHIPPED_PRESETS = (
    "lavision-309-15-3",
    "lavision-type-11",
    "lavision-type-7",
    "lavision-qr7-560-21.2",
)
"""Every shipped preset id, in the order the GUI lists them."""


class BoardPresetError(ValueError):
    """A preset id that is not shipped, or a preset file that is unreadable or malformed."""


def load_preset(preset_id: str) -> Dict[str, Any]:
    """The preset ``preset_id``, exactly as its file holds it (a new copy each call).

    Raises:
        BoardPresetError: ``preset_id`` is not a shipped preset, or its file cannot
            be read, is not YAML, fails the preset schema (every problem named by
            key), or names a different id.
    """
    if preset_id not in SHIPPED_PRESETS:
        raise BoardPresetError(
            f"no board preset {preset_id!r}; the shipped presets are "
            f"{', '.join(SHIPPED_PRESETS)}"
        )
    path = PRESETS_DIR / f"{preset_id}.yaml"
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BoardPresetError(f"board preset {path} cannot be read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise BoardPresetError(f"board preset {path} is not YAML: {exc}") from exc
    problems = preset_problems(doc)
    if problems:
        lines = "\n".join(f"  {p}" for p in problems)
        raise BoardPresetError(f"board preset {path} is malformed:\n{lines}")
    if doc["id"] != preset_id:
        raise BoardPresetError(
            f"board preset {path} has id {doc['id']!r}; its file name says {preset_id!r}"
        )
    return doc


def list_presets() -> List[Dict[str, str]]:
    """``{id, name, kind}`` of every shipped preset, in :data:`SHIPPED_PRESETS` order.

    Raises:
        BoardPresetError: A shipped preset file is missing or malformed.
    """
    out = []
    for preset_id in SHIPPED_PRESETS:
        doc = load_preset(preset_id)
        out.append({"id": doc["id"], "name": doc["name"], "kind": doc["kind"]})
    return out


def preset_board(preset_id: str) -> Dict[str, Any]:
    """The settings ``board`` block that holds preset ``preset_id``.

    ``{kind: preset, preset: <id>, geometry: <the preset file>}``; ``geometry`` is
    what the dot detector takes as its ``board``.

    Raises:
        BoardPresetError: As :func:`load_preset`.
    """
    return {
        "kind": PRESET_BOARD_KIND,
        "preset": preset_id,
        "geometry": load_preset(preset_id),
    }
