"""The schema of the per-source calibration settings sidecar (``settings.yaml``).

The sidecar is written and read by :mod:`pivtools_core.calibration_settings`; this
module says what a valid file holds, with the same node types as config.yaml's
schema (:mod:`.engine`):

* every key :func:`~pivtools_core.calibration_settings.default_settings` holds is
  required, because every writer starts a new file from it (a partial save merges
  into the file on disk, or into that template when there is none);
* three keys the template deliberately leaves out (``fit.use_release_object`` and
  the few-view ``fix_k2`` switch of the dotboard, ChArUco and stepped stereo
  blocks) are optional: their readers default them;
* every other key is refused, a removed one with what replaced it, a misspelt one
  with the nearest name;
* each value has the type, allowed names and range its reader needs.

``image.image_format`` and ``image.image_type`` may be null: a new file from
``pivtools-cli init-settings`` or a run import leaves them for the user to set,
and the loader refuses to read images until they are. Board geometry and
``rig.dt`` may be null until a model is generated, which refuses them unset.

Defaults are not here: ``default_settings()`` is their single source. A missing
key's hint names the value it holds, read from the template passed in.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import cv2
import yaml

from .engine import (
    ROOT_PATH,
    UNFILLED,
    Block,
    Field,
    Issue,
    MissingHint,
    Spec,
    Validator,
)
from .spec import IMAGE_TYPE_PIVRAW, IMAGE_TYPES

SCHEMA_VERSION = 1
"""The sidecar format this build reads and writes."""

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

# The mono fits a dotboard or ChArUco tab solves (pipeline.Calibrator.model_type).
PLANAR_MODEL_TYPES = ("pinhole", "polynomial")

# The stereo fits a stepped stereo tab solves (record.STEREO_MODEL_TYPES).
STEPPED_STEREO_MODEL_TYPES = ("pinhole", "polynomial3d")

# stepped_calibrate.calibrate_stereo_stepped's stereo configurations.
STEREO_CONFIGS = ("auto", "same_side", "transmission")

# The vector type a calibration is applied to.
PIV_TYPES = ("instantaneous", "ensemble")

# Every predefined ArUco dictionary: the ChArUco detector builds its board with
# getattr(cv2.aruco, aruco_dict).
ARUCO_DICTS = tuple(sorted(name for name in dir(cv2.aruco) if name.startswith("DICT_")))

# OpenCV's CharucoBoard needs at least 2 squares a side (one interior corner) and a
# marker strictly inside its square (0 < marker/square < 1); checked against
# opencv-python 4.12, which refuses each value outside these.
CHARUCO_MIN_SQUARES = 2

START_INDEX_HINT = (
    "delete it: calibration frames are numbered 1..N (removed 18 Oct 2026); "
    "set image.zero_based_indexing: true when the first file is numbered 0"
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


def _grid_spec_problem(value: Any) -> Optional[str]:
    """A headless world frame by dot grid indices: a JSON path, or the mapping itself."""
    if isinstance(value, str):
        return None
    if not isinstance(value, dict):
        return (
            "must be a path to a grid JSON, or {origin, x_axis, y_axis} "
            "of [col, row] pairs"
        )
    keys = ("origin", "x_axis", "y_axis")
    if sorted(value) != sorted(keys):
        return f"must have exactly the keys {', '.join(keys)}, got {', '.join(map(str, value))}"
    for key in keys:
        pair = value[key]
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
        ):
            return f"{key} must be a [col, row] pair of whole numbers, got {pair!r}"
    return None


def _grid_spec() -> Field:
    return Field("any", nullable=True, check=_grid_spec_problem)


def _few_view_switch() -> Field:
    """``fix_k2``: a stored GUI choice, absent until set; readers read absent as False."""
    return Field("bool", default=UNFILLED)


def _planar_model_type() -> Field:
    return Field("str", choices=PLANAR_MODEL_TYPES)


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


def _schema_version_problem(value: Any) -> Optional[str]:
    if value == SCHEMA_VERSION:
        return None
    return (
        f"is {value}; this PIVTOOLs reads version {SCHEMA_VERSION} (the file was "
        "written by another version)"
    )


SCHEMA = Block(
    fields={
        "schema_version": Field("int", check=_schema_version_problem),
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
                "self_cal_n_images": _count(1),
                "world_frame": Field("str"),
                "world_frame_cam2": Field("str", nullable=True),
                "world_frame_grid": _grid_spec(),
                "world_frame_grid_cam2": _grid_spec(),
                "use_release_object": Field("bool", default=UNFILLED),
            }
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
        "methods": Block(
            fields={
                "dotboard": Block(
                    fields={
                        "dot_spacing_mm": _positive(nullable=True),
                        "k_neighbors": _count(1),
                        "model_type": _planar_model_type(),
                        "fix_k2": _few_view_switch(),
                    }
                ),
                "charuco": Block(
                    fields={
                        "squares_h": _count(CHARUCO_MIN_SQUARES, nullable=True),
                        "squares_v": _count(CHARUCO_MIN_SQUARES, nullable=True),
                        "square_size": _positive(nullable=True),
                        "marker_ratio": Field(
                            "float", lo=0, lo_open=True, hi=1, hi_open=True
                        ),
                        "aruco_dict": Field("str", choices=ARUCO_DICTS),
                        "min_corners": _count(1),
                        "model_type": _planar_model_type(),
                        "fix_k2": _few_view_switch(),
                    }
                ),
                "stepped": Block(
                    fields={
                        "dot_spacing_mm": _positive(nullable=True),
                        "step_height_mm": _positive(nullable=True),
                        "board_thickness_mm": _positive(nullable=True),
                        "level_offset_mm": Field("float", nullable=True),
                    }
                ),
                "stepped_stereo": Block(
                    fields={
                        "stereo_config": Field("str", choices=STEREO_CONFIGS),
                        "model_type": Field("str", choices=STEPPED_STEREO_MODEL_TYPES),
                        "fix_k2": _few_view_switch(),
                    }
                ),
                "scale_factor": Block(
                    fields={
                        "px_per_mm": _positive(nullable=True),
                        "use_images": Field("bool"),
                    }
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


def _template_hint(template: Mapping[str, Any]) -> MissingHint:
    """The sidecar's missing-node hint: the value a new settings.yaml holds there.

    config.yaml's hints name what ``pivtools-cli init`` writes; a sidecar is made
    from ``template`` (``default_settings()``), so its value is the one named. A
    key inside a list entry has no template value and no hint.
    """

    def hint(spec: Spec, path: str, key: str, block: Mapping[str, Any]) -> str:
        if isinstance(spec, Block):
            return NEW_FILE_HINT
        value = _template_at(template, path)
        if value is _NO_TEMPLATE_VALUE:
            return ""
        return f"add '{key}: {_inline(value)}', the value a new settings.yaml has"

    return hint


def check(doc: Any, template: Mapping[str, Any]) -> Tuple[Any, List[Issue]]:
    """Check a sidecar document: the normalised document and every issue.

    ``template`` is ``default_settings()``, read only for missing keys' hints. The
    normalised document is ``doc`` copied, with the optional keys left out when
    absent. ``doc`` is not modified.
    """
    validator = Validator(missing_hint=_template_hint(template))
    if not isinstance(doc, dict):
        what = "the file is empty" if doc is None else f"got {type(doc).__name__}"
        validator.add(ROOT_PATH, f"must be a mapping of settings sections ({what})")
        return doc, validator.issues
    out = validator.node(SCHEMA, doc, "")
    return out, validator.issues
