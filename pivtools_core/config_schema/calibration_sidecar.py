"""The schema of the per-source calibration settings sidecar (``settings.yaml``).

The sidecar is written and read by :mod:`pivtools_core.calibration_settings`; this
module says what a valid file holds, with the same node types as config.yaml's
schema (:mod:`.engine`):

* every key :func:`~pivtools_core.calibration_settings.default_settings` holds is
  required, because every writer starts a new file from it (a partial save merges
  into the file on disk, or into that template when there is none);
* every other key is refused, a removed one with what replaced it, a misspelt one
  with the nearest name;
* each value has the type, allowed names and range its reader needs;
* a file of another ``schema_version`` is refused with that one problem: a file
  made by an older PIVTOOLs is recalibrated, not read.

The ``board`` block names the calibration board, one of three kinds:

* ``preset``: ``{kind: preset, preset: <id>, geometry: <the preset file>}``. The
  geometry is the shipped preset copied whole (checked against
  :mod:`.board_preset`), and is the dot detector's board drawing as it is;
* ``custom_dot``: a dot board the user describes (pitch, dot diameter, flat or
  stepped with its step, level offset and plate thickness), without fiducials;
* ``charuco``: a ChArUco board the user describes (squares, square size in metres,
  marker ratio, dictionary).

It is null until the user picks one; the readers that need a board refuse it then.

``image.image_format`` and ``image.image_type`` may be null: a new file from
``pivtools-cli init-settings`` or a run import leaves them for the user to set,
and the loader refuses to read images until they are. Board geometry and
``rig.dt`` may be null until a model is generated, which refuses them unset.

Defaults are not here: ``default_settings()`` and ``board_templates()`` are their
single source. A missing key's hint names the value it holds, read from the
templates passed in.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import cv2
import yaml

from .board_preset import PRESET
from .engine import (
    ROOT_PATH,
    Block,
    Field,
    Issue,
    MissingHint,
    Spec,
    Tagged,
    Validator,
    join_path,
)
from .spec import IMAGE_TYPE_PIVRAW, IMAGE_TYPES

SCHEMA_VERSION = 2
"""The sidecar format this build reads and writes (2: the ``board`` block)."""

OLDER_FILE_MESSAGE = (
    "this settings.yaml was made by an older PIVTOOLs, please recalibrate"
)
NEWER_FILE_MESSAGE = (
    "this settings.yaml was made by a newer PIVTOOLs; update PIVTOOLs to read it"
)

NON_CALIBRATION_IMAGE_TYPES = (IMAGE_TYPE_PIVRAW,)
"""PIV image types that are never a calibration source. A .pivraw file is a PIV
run: the acquisition app saves calibration images as TIFFs, each with an image
note."""

CALIBRATION_IMAGE_TYPES = tuple(
    t for t in IMAGE_TYPES if t not in NON_CALIBRATION_IMAGE_TYPES
)

PIVRAW_CALIBRATION_HINT = (
    "a .pivraw file is a PIV run; PIVTOOLS Acquisition saves calibration images as "
    "TIFFs (<project>/calibration/Cam<k>/%05d.tif): point the source at that folder "
    "with image format %05d.tif and image type standard"
)

# Stereo reconstruction's interpolators (stereo_model.reconstruct and the apply
# routes accept exactly these).
INTERPOLATORS = ("linear", "cubic", "lanczos")

# camera_model.DistortionModel's values.
DISTORTION_MODELS = ("standard", "rational", "tilted")

# The mono models the Planar tab stores (``methods.planar.model_type``). A polynomial
# is fitted in 2D on a flat board and in 3D on a stepped one
# (calibration_settings.planar_model_type), so the stored name says which family,
# and the board says which dimension.
PLANAR_MODEL_TYPES = ("pinhole", "polynomial")

# stepped_calibrate.calibrate_stereo_stepped's stereo configurations.
STEREO_CONFIGS = ("auto", "same_side", "transmission")

PRESET_BOARD_KIND = "preset"
CUSTOM_DOT_BOARD_KIND = "custom_dot"
CHARUCO_BOARD_KIND = "charuco"
BOARD_KINDS = (PRESET_BOARD_KIND, CUSTOM_DOT_BOARD_KIND, CHARUCO_BOARD_KIND)
"""The kinds of ``board`` block: a shipped preset, a custom dot board, a ChArUco board."""

OLD_BOARD_KIND_HINT = (
    "the board is now a preset (kind: preset), a custom dot board, flat or stepped "
    "(kind: custom_dot), or a ChArUco board (kind: charuco)"
)

# The vector type a calibration is applied to.
PIV_TYPES = ("instantaneous", "ensemble")

# Every predefined ArUco dictionary: the ChArUco detector builds its board with
# getattr(cv2.aruco, aruco_dict).
ARUCO_DICTS = tuple(sorted(name for name in dir(cv2.aruco) if name.startswith("DICT_")))

# The image directions a scale-factor axis can point along.
SCALE_FACTOR_DIRECTIONS = ("right", "left", "up", "down")

# The (+X, +Y) direction pairs that make a right-handed frame with +Z toward the camera:
# +Y a quarter turn counter-clockwise from +X on the screen. The other four perpendicular
# pairs are mirrored and refused.
SCALE_FACTOR_AXIS_PAIRS = (
    ("right", "up"),
    ("left", "down"),
    ("up", "left"),
    ("down", "right"),
)

# OpenCV's CharucoBoard needs at least 2 squares a side (one interior corner) and a
# marker strictly inside its square (0 < marker/square < 1): opencv-python 4.14's
# CharucoBoard asserts size.width > 1 && size.height > 1 && markerLength > 0 &&
# squareLength > markerLength.
CHARUCO_MIN_SQUARES = 2

START_INDEX_HINT = (
    "delete it: calibration frames are numbered 1..N (removed 18 Oct 2026); "
    "set image.zero_based_indexing: true when the first file is numbered 0"
)

REMOVED_WORLD_FRAME_KEYS = (
    "world_frame",
    "world_frame_cam2",
    "world_frame_grid",
    "world_frame_grid_cam2",
)
"""The headless world-frame inputs the fit block held before the clicks moved out."""

WORLD_FRAME_CLICKS_HINT = (
    "delete it: the world-frame clicks are stored with the model, in the inputs.mat "
    "beside it; click them in the GUI Calibration tab"
)

NEW_FILE_HINT = (
    "every settings.yaml written today has it; see the fix line at the end of this "
    "message"
)
"""Hint for a missing section: its whole default block is too long for one line."""


def _positive(nullable: bool = False) -> Field:
    """A length or time: a number above zero."""
    return Field("float", lo=0, lo_open=True, nullable=nullable)


def _count(lo: int, nullable: bool = False) -> Field:
    return Field("int", lo=lo, nullable=nullable)


def _pixel(nullable: bool) -> Field:
    """An image point ``[x, y]`` in pixels."""
    return Field("list", item=Field("float"), length=2, nullable=nullable)


def _preset_id_matches(board: dict, path: str) -> List[Issue]:
    """A preset board's ``preset`` names the preset its copied geometry is."""
    geometry = board.get("geometry")
    if not isinstance(geometry, dict) or not isinstance(geometry.get("id"), str):
        return []
    if board.get("preset") == geometry["id"]:
        return []
    return [
        Issue(
            join_path(path, "preset"),
            f"is {board.get('preset')!r}, but the copied geometry is preset "
            f"{geometry['id']!r}",
            "pick the preset again in the Calibration tab, which copies its geometry",
        )
    ]


def _scale_factor_pair_is_right_handed(block: dict, path: str) -> List[Issue]:
    """The scale-factor ``x_dir``/``y_dir`` pair is one of the four right-handed pairs."""
    pair = (block.get("x_dir"), block.get("y_dir"))
    if not all(d in SCALE_FACTOR_DIRECTIONS for d in pair):
        return []  # an unknown direction is the field's own issue
    if pair in SCALE_FACTOR_AXIS_PAIRS:
        return []
    return [
        Issue(
            path,
            f"has x_dir {pair[0]!r} with y_dir {pair[1]!r}, which is not a "
            "right-handed frame (+Y a quarter turn counter-clockwise from +X)",
            "use one of "
            + ", ".join(f"({x}, {y})" for x, y in SCALE_FACTOR_AXIS_PAIRS),
        )
    ]


BOARD = Tagged(
    tag="kind",
    variants={
        PRESET_BOARD_KIND: Block(
            fields={"preset": Field("str"), "geometry": PRESET},
            checks=(_preset_id_matches,),
        ),
        CUSTOM_DOT_BOARD_KIND: Block(
            fields={
                "pitch_mm": _positive(nullable=True),
                "dot_diameter_mm": _positive(nullable=True),
                "stepped": Field("bool"),
                # Null until typed; detection refuses a custom board without its
                # pitch or dot diameter. Stepped boards only: the height between the
                # two levels and the in-plane shift of the second lattice (both
                # required at detection), and the plate thickness a camera behind
                # the board sees through.
                "step_mm": _positive(nullable=True),
                "level_offset_mm": Field("float", nullable=True),
                "thickness_mm": _positive(nullable=True),
            }
        ),
        CHARUCO_BOARD_KIND: Block(
            fields={
                "squares_h": _count(CHARUCO_MIN_SQUARES, nullable=True),
                "squares_v": _count(CHARUCO_MIN_SQUARES, nullable=True),
                "square_size": _positive(nullable=True),
                "marker_ratio": Field("float", lo=0, lo_open=True, hi=1, hi_open=True),
                "aruco_dict": Field("str", choices=ARUCO_DICTS),
            }
        ),
    },
    removed={"dotboard": OLD_BOARD_KIND_HINT, "stepped": OLD_BOARD_KIND_HINT},
    nullable=True,
)


OVERLAP_PAIR = Block(
    fields={
        "camera_a": _count(1),
        "camera_b": _count(1),
        "pixel_on_a": _pixel(nullable=True),
        "pixel_on_b": _pixel(nullable=True),
        "frame_a": _count(1),
        "frame_b": _count(1),
    }
)


SCHEMA = Block(
    fields={
        "schema_version": Field("int"),
        "image": Block(
            fields={
                "image_format": Field("str", nullable=True),
                "image_type": Field(
                    "str",
                    choices=CALIBRATION_IMAGE_TYPES,
                    removed={
                        t: PIVRAW_CALIBRATION_HINT for t in NON_CALIBRATION_IMAGE_TYPES
                    },
                    nullable=True,
                ),
                "n_views": _count(1, nullable=True),
                "zero_based_indexing": Field("bool"),
                "use_camera_subfolders": Field("bool"),
                "camera_subfolders": Field("list", item=Field("str")),
            },
            removed={"start_index": START_INDEX_HINT},
        ),
        "rig": Block(
            fields={
                "camera": _count(1),
                "camera_pair": Field("list", item=_count(1), length=2),
                "dt": _positive(nullable=True),
                "datum_frame": _count(1),
                "interpolator": Field("str", choices=INTERPOLATORS),
                "piv_type": Field("str", choices=PIV_TYPES),
            }
        ),
        "fit": Block(
            fields={
                "distortion_model": Field("str", choices=DISTORTION_MODELS),
                "fix_aspect_ratio": Field("bool"),
                "fix_k2": Field("bool"),
                "use_release_object": Field("bool"),
                "self_cal_n_images": _count(1),
            },
            removed={key: WORLD_FRAME_CLICKS_HINT for key in REMOVED_WORLD_FRAME_KEYS},
        ),
        "global_coordinates": Block(
            fields={
                "enabled": Field("bool"),
                "datum_camera": _count(1),
                "datum_pixel": _pixel(nullable=True),
                "datum_physical": Field("list", item=Field("float"), length=2),
                "datum_frame": _count(1),
                "overlap_pairs": Field("list", item=OVERLAP_PAIR),
            }
        ),
        "board": BOARD,
        "methods": Block(
            fields={
                "planar": Block(
                    fields={"model_type": Field("str", choices=PLANAR_MODEL_TYPES)}
                ),
                "stereo": Block(
                    fields={"stereo_config": Field("str", choices=STEREO_CONFIGS)}
                ),
                "charuco": Block(fields={"min_corners": _count(1)}),
                "scale_factor": Block(
                    fields={
                        "px_per_mm": _positive(nullable=True),
                        "use_images": Field("bool"),
                        "x_dir": Field("str", choices=SCALE_FACTOR_DIRECTIONS),
                        "y_dir": Field("str", choices=SCALE_FACTOR_DIRECTIONS),
                    },
                    checks=(_scale_factor_pair_is_right_handed,),
                ),
            }
        ),
    }
)


_NO_TEMPLATE_VALUE = object()


def _inline(value: Any) -> str:
    """``value`` as one line of YAML flow style, for a hint."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10_000).strip()
    return text.removesuffix("...").strip()


def _template_at(template: Mapping[str, Any], path: str) -> Any:
    """The template's value at dotted ``path``, or a sentinel inside a list entry."""
    node: Any = template
    for part in path.split("."):
        if "[" in part or not isinstance(node, Mapping) or part not in node:
            return _NO_TEMPLATE_VALUE
        node = node[part]
    return node


_BOARD_PATH = "board"


def _template_hint(
    template: Mapping[str, Any], board_templates: Mapping[str, Mapping[str, Any]]
) -> MissingHint:
    """The sidecar's missing-node hint: the value a new settings.yaml holds there.

    config.yaml's hints name what ``pivtools-cli init`` writes; a sidecar is made
    from ``template`` (``default_settings()``), and a custom board from its kind's
    entry in ``board_templates``, so that value is the one named. A key inside a
    list entry or a preset's copied geometry has no template value and no hint.
    """

    def hint(spec: Spec, path: str, key: str, block: Mapping[str, Any]) -> str:
        if isinstance(spec, Block):
            return NEW_FILE_HINT
        if path.startswith(_BOARD_PATH + "."):
            kind_template = board_templates.get(block.get("kind"), {})
            value = kind_template.get(path[len(_BOARD_PATH) + 1 :], _NO_TEMPLATE_VALUE)
        else:
            value = _template_at(template, path)
        if value is _NO_TEMPLATE_VALUE:
            return ""
        return f"add '{key}: {_inline(value)}', the value a new settings.yaml has"

    return hint


def _version_issue(doc: Mapping[str, Any]) -> Optional[Issue]:
    """The one issue of a file of another schema version, or None.

    Such a file is refused whole: listing every key the formats differ by would
    bury the one thing to do, which is to recalibrate (or update PIVTOOLs).
    """
    version = doc.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        return None
    if version < SCHEMA_VERSION:
        return Issue("schema_version", f"is {version}: {OLDER_FILE_MESSAGE}")
    if version > SCHEMA_VERSION:
        return Issue("schema_version", f"is {version}: {NEWER_FILE_MESSAGE}")
    return None


def check(
    doc: Any,
    template: Mapping[str, Any],
    board_templates: Mapping[str, Mapping[str, Any]],
) -> Tuple[Any, List[Issue]]:
    """Check a sidecar document: the normalised document and every issue.

    ``template`` is ``default_settings()`` and ``board_templates`` is
    ``board_templates()``, read only for missing keys' hints. The normalised
    document is ``doc`` copied. ``doc`` is not modified. A file of another
    ``schema_version`` has that one issue.
    """
    validator = Validator(missing_hint=_template_hint(template, board_templates))
    if not isinstance(doc, dict):
        what = "the file is empty" if doc is None else f"got {type(doc).__name__}"
        validator.add(ROOT_PATH, f"must be a mapping of settings sections ({what})")
        return doc, validator.issues
    version_issue = _version_issue(doc)
    if version_issue is not None:
        return doc, [version_issue]
    out = validator.node(SCHEMA, doc, "")
    return out, validator.issues
