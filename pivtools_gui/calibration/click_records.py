"""calibration.click_records — the user's three clicks on a view, as the world frame means them.

The user clicks the origin dot, a dot along +X and a dot along +Y of the WORLD frame: +Y up
the board's front face and +Z = X x Y out of it, as DaVis has it for a LaVision plate (the
board frame, :func:`~.detection.dot_board.board_frame_points`), up to a turn about Z. Seen
from the front, +Y turns counter-clockwise from +X on the image; seen from the back, the
board frame is mirrored on the image and +Y turns clockwise. So the turn of the clicks on
the image says which face the camera sees. A clockwise set on a drawing with no back face
is a mirrored click set, and is refused.

The limit: on a two-sided stepped drawing with no fiducials in view, a mirrored click set
on the front face cannot be told apart from a correct click set on the back face (the two
differ by a reflection through the board plane and a translation, which the image of
unmarked dots does not show), so it is read as the back face.

A view the fiducials label keeps its drawing labels; clicks on it are read only as the
world frame, on camera 1's datum view, or, in a stereo pair, as the dots the other camera's
clicks are tied to (:func:`labelled_record`).

A view the board's fiducials cannot label is labelled from its clicks on the drawing's
lattices with no extent: the origin dot is index (0, 0) of its level's lattice and every
other dot is counted from it, so no dot is lost off the edge of a drawing the clicks do not
place. The world position of the origin dot is the record's ``origin_mm``, applied by the
frame, never by the labels. Such labels count from that view's own clicked origin.

A stereo pair matches the two cameras' dots by their labels, so at a view the solve pairs
where either camera is labelled by its clicks, the user clicks the SAME origin, +X and +Y
dots in both cameras, and the two click records tie the cameras' labels
(:func:`tie_stereo_labels`): two cameras labelled by clicks on the same dots carry the same
labels; a camera labelled by its clicks beside one labelled by its fiducials is relabelled
into the board's labels, which the fiducial camera's clicks land on.

A click request, as the GUI sends it per (camera, view)::

    {"origin": {"px": [x, y], "level": 0 | 1},   # level: stepped boards only, 0 = the
     "x_axis": {"px": [x, y]},                   # level nearer the camera (peak), 1 = the
     "y_axis": {"px": [x, y]},                   # farther (trough)
     "origin_mm": [X, Y] | None}

Pixels are image-down with (0, 0) the centre of the top-left pixel. The stored record has
the same shape, with each role carrying the label of the point it snapped to: on a dot
board ``{px, index, lattice, level}``, on a ChArUco board ``{px, corner_id}``.

A ChArUco board's corners are labelled by their ids on every view, so its clicks label
nothing: they are read only as the world frame, on camera 1's datum view, exactly as clicks
on a dot-board view the fiducials labelled.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pivtools_core.config_schema.board_preset import STEPPED_BOARD

from . import world_frame as WF
from .detection.base import DetectionResult
from .detection.charuco import CharucoBoardDetector, CharucoParams
from .detection.dot_board import (
    BACK_SIDE,
    FRONT_SIDE,
    DotBoardDetector,
    DotBoardParams,
    board_frame_points,
)
from .detection.dots import ANCHORED_BY_CLICKS, NEEDS_CLICKS, OK, REFUSED
from .detection.dots.clicks import CLICK_KEYS, CLICKED_LEVEL, click_xy
from .detection.dots.fiducials import is_number

BoardParams = Union[DotBoardParams, CharucoParams]

# The three clicks, named as the dot detector names them.
CLICK_ROLES = CLICK_KEYS
ROLE_NAMES = {"origin": "origin", "x_axis": "+X", "y_axis": "+Y"}
# The label a click carries: a dot's drawing label, or a ChArUco corner's id.
LABEL_FIELDS = ("index", "lattice", "level")
CHARUCO_LABEL_FIELDS = ("corner_id",)
CHARUCO = CharucoBoardDetector.board_type
# The two levels of a stepped board by the detector's name for the one the origin is on,
# indexed by the level number (0 nearer the camera).
CLICKED_LEVEL_NAMES = tuple(sorted(CLICKED_LEVEL, key=CLICKED_LEVEL.__getitem__))
# The detector reads the y click along the drawing's -j: +Y of the board frame runs up the
# drawing, against its second index.
WORLD_Y_ALONG = "-j"
# Minimum |sin| of the angle between the clicked +X and +Y image directions for their turn
# to be read (about 3 degrees); nearer collinear, its sign is noise.
CHIRALITY_MIN_SIN = 0.05

MIRRORED_CLICKS = (
    "the clicks make a mirrored frame: +Y turns clockwise from +X on the image, so "
    "+X x +Y points into the board, and this board's drawing has no back face for the "
    "camera to be seeing; click +Y on the other side of the origin"
)


# Clicks on a view the fiducials labelled do not label it; they are read only as the
# world frame, on the view that sets it, or as the dots a stereo pair ties its cameras by.
LABELLED_VIEW_NOT_FRAME = (
    "this view is labelled by the board's fiducials, and clicks on such a view are read "
    "only on camera 1's datum view, where they set the world frame, or in a stereo pair "
    "at a view the two cameras are tied at (every view of a flat board, the datum view "
    "of a stepped one); clear these clicks or click on such a view"
)
# The same for a ChArUco board, whose corners every view labels by their ids.
CHARUCO_VIEW_NOT_FRAME = (
    "a ChArUco board's corners are labelled by their ids, and clicks on its views are "
    "read only as the world frame, on camera 1's datum view; clear these clicks or click "
    "on the datum view"
)

# The datum's click record carries its own origin_mm: a typed one beside it is refused.
TYPED_ORIGIN_BESIDE_CLICKS = (
    "the datum view has saved clicks, which carry the world X, Y of their origin "
    "(their origin_mm); a typed origin_mm is for a datum without clicks: clear the datum's "
    "clicks or the typed origin_mm"
)

# A stereo pair matches the two cameras' dots by their labels. A view labelled by its
# clicks alone is numbered from its own clicked origin, so its labels are tied to the other
# camera's by the user's clicks on the same origin, +X and +Y dots in both cameras
# (:func:`tie_stereo_labels`); a view that cannot be tied is refused before any solve.
STEREO_LABELLING_REFUSED = (
    "a stereo pair matches the two cameras dot for dot by their labels, and {problems}"
)
CLICKS_MISSING = (
    "at {where}, camera {clicked} is labelled by its clicks and camera {other} has no "
    "clicks there; click the same origin, +X and +Y dots in camera {other} at {where}"
)
# A view labelled by clicks always has its click record; without one, its stored
# detection outlived its clicks.
CLICK_RECORD_MISSING = (
    "at {where}, camera {camera} is labelled by clicks that are no longer saved; detect "
    "the view again and click it"
)
# The detector labels every dot from the clicks, then its quality check may drop a dot,
# a clicked one among them: the click is on a dot, but on none the view returns.
CLICKED_DOT_DROPPED = "the clicked {role} dot was dropped by the detector's quality check: click another dot"
# Two images tied by clicks on the same three dots (:func:`tie_pair`) are named in full
# ("camera 2 image 4"); a stereo pair's two cameras are named by number at a named view,
# so each stereo sentence is the pair sentence with "camera" before each number.
_NOT_SAME_DOTS_IN = (
    "the clicks in {first} and {second} cannot be on the same origin, +X and +Y dots: "
    "{why}; click the same three dots in both {what}"
)
PAIR_NOT_SAME_DOTS = _NOT_SAME_DOTS_IN.format(
    first="{first}", second="{second}", why="{why}", what="images"
)
NOT_SAME_DOTS = "at {where}, " + _NOT_SAME_DOTS_IN.format(
    first="camera {first}", second="camera {second}", why="{why}", what="cameras"
)
PAIR_FACES_DIFFER = (
    "{first} sees the {side1} face of the board and {second} the {side2} face, so no "
    "dot is seen by both and clicks cannot tie their labels"
)
FACES_DIFFER = "at {where}, " + PAIR_FACES_DIFFER.format(
    first="camera {first}", second="camera {second}", side1="{side1}", side2="{side2}"
)
# Why two click records cannot be on the same three dots (NOT_SAME_DOTS).
OPPOSITE_TURNS = "they turn opposite ways on the board"
OTHER_BOARD_LABELS = "they land on dots with different board labels"
PAIR_NOT_ALONG_AXES = (
    "the +X and +Y dots of {image} are not along a row and a column of the board"
)
NOT_ALONG_AXES = PAIR_NOT_ALONG_AXES.format(image="camera {camera}")
PAIR_OFF_LATTICE = (
    "{clicked}'s dots do not fall on the board's lattices when its labels are laid on "
    "{other}'s"
)
OFF_LATTICE = PAIR_OFF_LATTICE.format(
    clicked="camera {clicked}", other="camera {other}"
)
# A ChArUco board's corner ids label every image, so there is nothing for clicks to tie.
CHARUCO_NOT_PAIRED = (
    "a ChArUco board's corners are labelled by their ids on every image, so its images "
    "are not tied by clicks"
)
# Nor anything for an index to place.
CHARUCO_NOT_PLACED = (
    "a ChArUco board's corners are labelled by their ids on every image, so its images "
    "are not placed by an index"
)
# What labelled the dots of an image tied to another by clicks on the same three dots
# (``DetectionResult.anchored_by``): its labels are the other image's, so it counts as
# labelled and can be the labelled side of a later tie.
ANCHORED_BY_TIE = "tied"

# The status a click-save route answers for a view whose record it cleared.
VIEW_CLEARED = "cleared"


def view_payload(status: str, reason: str, record: Optional[dict], n_dots: int) -> dict:
    """One clicked view as the click-save routes answer it."""
    return {"status": status, "reason": reason, "record": record, "n_dots": n_dots}


class ClicksRefused(ValueError):
    """The clicks cannot label the view; the message says which click and why."""


def _px(value: Any, field: str) -> list:
    """A click field as two floats, by the dot detector's own rule (``click_xy``)."""
    return click_xy(value, field).tolist()


def check_origin_mm(value: Any) -> Optional[list]:
    """The world X, Y mm of the origin typed for a datum without clicks: two finite
    numbers, or None (the origin at world (0, 0)). ``ValueError`` names a malformed one."""
    if value is None:
        return None
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(is_number(v) for v in value)
    ):
        raise ValueError(
            f"origin_mm must be two finite numbers [X, Y] or null, got {value!r}"
        )
    return [float(value[0]), float(value[1])]


def stored_origin_mm(
    typed_given: bool,
    typed: Optional[list],
    stored: Optional[list],
    datum_record: Optional[Mapping[str, Any]],
) -> Optional[list]:
    """The typed origin_mm a click save leaves stored: the request's when it names one
    (``typed_given``), else the one already ``stored``. ``ClicksRefused``
    (``TYPED_ORIGIN_BESIDE_CLICKS``) when it would sit beside camera 1's datum click
    record, which names the origin itself."""
    origin_mm = typed if typed_given else stored
    if origin_mm is not None and datum_record is not None:
        raise ClicksRefused(TYPED_ORIGIN_BESIDE_CLICKS)
    return origin_mm


def check_click_request(request: Mapping[str, Any], stepped: bool) -> dict:
    """The validated click request; ``ValueError`` naming the first malformed field.

    ``origin.level`` is required on a stepped board (0 or 1) and refused on a flat one.
    """
    if not isinstance(request, Mapping):
        raise ValueError(
            f"clicks must be a mapping of origin, x_axis, y_axis and origin_mm, got "
            f"{type(request).__name__}"
        )
    out: dict = {}
    for role in CLICK_ROLES:
        entry = request.get(role)
        if not isinstance(entry, Mapping):
            raise ValueError(f"clicks {role} must be a mapping with px, got {entry!r}")
        out[role] = {"px": _px(entry.get("px"), f"{role}.px")}
    level = request["origin"].get("level")
    if stepped:
        if level not in (0, 1) or isinstance(level, bool):
            raise ValueError(
                "clicks origin.level must be 0 (the level nearer the camera) or 1 (the "
                f"farther) on a stepped board, got {level!r}"
            )
        out["origin"]["level"] = int(level)
    elif level not in (None, 0) or isinstance(level, bool):
        raise ValueError(
            f"clicks origin.level must be absent on a flat board, got {level!r}"
        )
    if "origin_mm" not in request:
        raise ValueError(
            "clicks lack origin_mm (null for the world origin on the origin dot)"
        )
    om = request["origin_mm"]
    out["origin_mm"] = None if om is None else _px(om, "origin_mm")
    return out


def click_side(request: Mapping[str, Any]) -> str:
    """The face of the board the camera sees, from the turn of the clicks on the image.

    In image-down pixels a counter-clockwise turn from +X to +Y has a negative cross
    product: the front. Clockwise: the back. Nearly in line: ``ClicksRefused``.
    """
    o, x, y = (np.asarray(request[r]["px"], dtype=np.float64) for r in CLICK_ROLES)
    vx, vy = x - o, y - o
    cross = float(vx[0] * vy[1] - vx[1] * vy[0])
    if abs(cross) < CHIRALITY_MIN_SIN * float(np.linalg.norm(vx) * np.linalg.norm(vy)):
        raise ClicksRefused(
            "the +X and +Y clicks are nearly in line on the image; click +Y along the "
            "other grid line from the origin"
        )
    return FRONT_SIDE if cross < 0.0 else BACK_SIDE


def clicked_board(board: Mapping[str, Any]) -> dict:
    """The drawing a clicked view is labelled on: its lattices with no extent.

    Every level keeps its lattice and offset, and the drawing its ``origin_index`` (so a
    label means the same board-frame point on either drawing); each level's size, missing
    sites and fiducials are dropped, so the clicked origin is index (0, 0) of its lattice
    and no dot falls off the drawing.
    """
    out = copy.deepcopy(dict(board))
    for side in out["sides"].values():
        for level in side["levels"]:
            level.update(nx=None, ny=None, missing=[], fiducials=[])
    return out


def detector_clicks(request: Mapping[str, Any], board: Mapping[str, Any]) -> dict:
    """The dot detector's click record for a checked click request on ``board``.

    The face comes from :func:`click_side`. A back-face turn on a drawing with no back face
    is a mirrored click set (``ClicksRefused`` with ``MIRRORED_CLICKS``).
    """
    side = click_side(request)
    if side not in board["sides"]:
        raise ClicksRefused(MIRRORED_CLICKS)
    out = {role: list(request[role]["px"]) for role in CLICK_ROLES}
    out["y_axis_along"] = WORLD_Y_ALONG
    if board["kind"] == STEPPED_BOARD:
        out["clicked_level"] = CLICKED_LEVEL_NAMES[request["origin"]["level"]]
        out["side"] = side
    return out


def detect_clicked(
    image: np.ndarray, board: Mapping[str, Any], request: Mapping[str, Any]
) -> DetectionResult:
    """Detect one view labelled from its clicks on the board's :func:`clicked_board`."""
    plain = clicked_board(board)
    return DotBoardDetector(DotBoardParams(plain)).detect(
        image, detector_clicks(request, board)
    )


def clicked_record(request: Mapping[str, Any], detection: DetectionResult) -> dict:
    """The stored click record of a view labelled from ``request``: each click with its label.

    The labels are the detection's ``click_labels``: the detector's of the clicked sites,
    read before any quality gate, so a clicked dot the detection does not return keeps its
    label. A detection the clicks did not label raises ``ClicksRefused`` with the
    detector's reason.
    """
    labels = detection.click_labels
    if not detection.success or labels is None:
        raise ClicksRefused(f"the clicks did not label this view: {detection.reason}")
    out = {
        role: {**request[role], **label}
        for role, label in zip(CLICK_ROLES, labels, strict=True)
    }
    out["origin_mm"] = request["origin_mm"]
    return out


def labelled_record(
    request: Mapping[str, Any], detection: DetectionResult, params: BoardParams
) -> dict:
    """The click record of clicks on a labelled view (by fiducials, or ChArUco corner ids):
    its world frame.

    Each click is snapped to its point (:func:`world_frame.label_clicks`) and keeps that
    point's label (a dot's drawing label, a ChArUco corner's id); on a stepped board the
    origin's level must be the one the request names, and the frame the clicks make must
    resolve (:func:`world_frame.resolve_frame` refuses a mirrored frame, +X and +Y not
    along two perpendicular board axes, or a handedness that disagrees with the face
    seen). ``ClicksRefused`` names why not.
    """
    px = {role: request[role]["px"] for role in CLICK_ROLES}
    try:
        record = WF.label_clicks(detection, px, request["origin_mm"])
    except WF.ClickOffDot as exc:
        raise ClicksRefused(str(exc)) from exc
    level = request["origin"].get("level")
    if level is not None and record["origin"]["level"] != level:
        raise ClicksRefused(
            f"the origin click is on level {record['origin']['level']} of the board and "
            f"the clicks name level {level}; click the origin on the level it names"
        )
    try:
        WF.resolve_frame(detection, params, record)
    except ValueError as exc:
        raise ClicksRefused(str(exc)) from exc
    return record


def view_record(
    detection: DetectionResult,
    load_image: Callable[[], np.ndarray],
    params: BoardParams,
    request: Mapping[str, Any],
    frame_view: bool,
    tie_view: bool,
) -> Tuple[DetectionResult, dict]:
    """``(detection, record)`` of one view the user clicked, from its detection without clicks.

    A dot-board view that needs clicks is detected from them (:func:`detect_clicked`, its
    image from ``load_image``) and its record holds the labels they land on. A labelled
    view (by the board's fiducials, or a ChArUco board's corner ids) keeps its detection,
    and its clicks are accepted as :func:`labelled_record` only where they are read: on
    the view that sets the world frame (``frame_view``: camera 1's datum view), or on a
    dot board at a view a stereo pair ties its two cameras at (``tie_view``: every view of
    a flat pair, the datum view of a stepped one), where they are the dots the other
    camera's clicks are tied to (:func:`tie_stereo_labels`). A ChArUco board's corner ids
    label both cameras, so its clicks are read only on the frame view. A refused view, or
    clicks that cannot be read, raise ``ClicksRefused`` naming why.
    """
    if detection.status == NEEDS_CLICKS:
        det = detect_clicked(load_image(), params.board, request)
        return det, clicked_record(request, det)
    if detection.status != OK:
        raise ClicksRefused(f"the view was not detected: {detection.reason}")
    charuco = isinstance(params, CharucoParams)
    if not (frame_view or (tie_view and not charuco)):
        raise ClicksRefused(
            CHARUCO_VIEW_NOT_FRAME if charuco else LABELLED_VIEW_NOT_FRAME
        )
    return detection, labelled_record(request, detection, params)


def _whole(value: Any) -> bool:
    """An integer that is not a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def check_stored_record(record: Any, board_type: str) -> dict:
    """A stored click record of a ``board_type`` board as plain lists; ``ValueError``
    naming the first malformed field.

    Each role holds ``px`` (two numbers) and its label: on a ChArUco board ``corner_id``
    (an integer); on a dot board ``index`` (two integers), ``lattice`` (a string, or None
    on a board without lattices) and ``level`` (an integer, or None). ``origin_mm`` is
    two numbers or None.
    """
    if not isinstance(record, Mapping):
        raise ValueError(
            f"a click record must be a mapping, got {type(record).__name__}"
        )
    out: dict = {}
    for role in CLICK_ROLES:
        entry = record.get(role)
        if not isinstance(entry, Mapping):
            raise ValueError(f"the click record has no {role}")
        if board_type == CHARUCO:
            corner_id = entry.get("corner_id")
            if not _whole(corner_id):
                raise ValueError(
                    f"{role}.corner_id must be an integer, got {corner_id!r}"
                )
            out[role] = {
                "px": _px(entry.get("px"), f"{role}.px"),
                "corner_id": int(corner_id),
            }
            continue
        index = entry.get("index")
        if not (
            isinstance(index, (list, tuple))
            and len(index) == 2
            and all(_whole(v) for v in index)
        ):
            raise ValueError(f"{role}.index must be two integers, got {index!r}")
        absent = [k for k in ("lattice", "level") if k not in entry]
        if absent:
            raise ValueError(
                f"{role}.{absent[0]} is missing (null on a board without it)"
            )
        lattice, level = entry["lattice"], entry["level"]
        if lattice is not None and not isinstance(lattice, str):
            raise ValueError(
                f"{role}.lattice must be a string or null, got {lattice!r}"
            )
        if level is not None and not isinstance(level, (int, np.integer)):
            raise ValueError(f"{role}.level must be an integer or null, got {level!r}")
        out[role] = {
            "px": _px(entry.get("px"), f"{role}.px"),
            "index": [int(v) for v in index],
            "lattice": lattice,
            "level": None if level is None else int(level),
        }
    if "origin_mm" not in record:
        raise ValueError("the click record has no origin_mm")
    om = record["origin_mm"]
    out["origin_mm"] = None if om is None else _px(om, "origin_mm")
    return out


def request_from_record(record: Mapping[str, Any], board: Mapping[str, Any]) -> dict:
    """The click request a stored record was made from: its pixels, the origin's level on a
    stepped board, and its ``origin_mm``."""
    out = {role: {"px": list(record[role]["px"])} for role in CLICK_ROLES}
    if board["kind"] == STEPPED_BOARD:
        out["origin"]["level"] = int(record["origin"]["level"])
    out["origin_mm"] = record["origin_mm"]
    return out


def _dot_board_type(board: Mapping[str, Any]) -> str:
    """The detection ``board_type`` of a dot-board drawing."""
    return "stepped" if board["kind"] == STEPPED_BOARD else "dotboard"


def _point_noun(board_type: str) -> str:
    """What a click lands on: a ChArUco board's corner, or a dot."""
    return "corner" if board_type == CHARUCO else "dot"


def _refused(board_type: str, reason: str) -> DetectionResult:
    """A view the stored clicks cannot label: refused, no points, ``reason`` naming the click."""
    return DetectionResult(
        success=False,
        board_type=board_type,
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status=REFUSED,
        reason=reason,
    )


def check_labelled_record(
    detection: DetectionResult, record: Mapping[str, Any]
) -> DetectionResult:
    """A labelled view with its stored click record checked, from the two alone (no image).

    The record's clicks must still snap to the points they were saved on (the dots with
    their drawing labels, or the ChArUco corners with their ids): the view is returned as
    it is when they do, else refused naming the click (or the click off every point).
    """
    kind = detection.board_type
    px = {role: record[role]["px"] for role in CLICK_ROLES}
    try:
        fresh = WF.label_clicks(detection, px, record["origin_mm"])
    except WF.ClickOffDot as exc:
        return _refused(
            kind, f"the stored clicks no longer land on {_point_noun(kind)}s: {exc}"
        )
    refusal = relabel_refusal(record, fresh, kind)
    return detection if refusal is None else _refused(kind, refusal)


def apply_clicks(
    detections: Sequence[DetectionResult],
    frames: Sequence[int],
    records: Mapping[int, Mapping[str, Any]],
    load_image: Callable[[int], np.ndarray],
    board: Mapping[str, Any],
) -> List[DetectionResult]:
    """One camera's detections with each view that needs clicks labelled from its stored record.

    ``detections[n]`` is the view of frame ``frames[n]``; ``records`` maps a frame to its
    stored click record. A view that needs clicks and has a record is detected again from
    its clicks (``load_image(frame)`` gives its image), and the labels its clicks land on
    must be the stored ones: a view whose click now lands on another dot is refused, naming
    the click. A view the fiducials labelled keeps its labels (its record is the world
    frame), and its stored clicks must still snap to the dots they were saved on, or it is
    refused the same way (:func:`check_labelled_record`). Every other view is returned as
    it is.
    """
    out = list(detections)
    for n, frame in enumerate(frames):
        record = records.get(int(frame))
        if record is None:
            continue
        out[n] = labelled_from_record(
            out[n],
            record,
            lambda request, frame=frame: detect_clicked(
                load_image(int(frame)), board, request
            ),
            board,
        )
    return out


def labelled_from_record(
    detection: DetectionResult,
    record: Mapping[str, Any],
    detect: Callable[[Mapping[str, Any]], DetectionResult],
    board: Mapping[str, Any],
) -> DetectionResult:
    """One dot-board view with its stored click record applied (:func:`apply_clicks`).

    A view that needs clicks is detected from them (``detect(request)``, the click request
    the record gives), and the labels its clicks land on must be the stored ones, else it
    is refused naming the click. A view the fiducials labelled keeps its labels, and its
    stored clicks must still snap to the dots they were saved on
    (:func:`check_labelled_record`). Any other view is returned as it is.
    """
    if detection.status == OK:
        return check_labelled_record(detection, record)
    if detection.status != NEEDS_CLICKS:
        return detection
    request = request_from_record(record, board)
    try:
        det = detect(request)
        fresh = clicked_record(request, det)
    except ClicksRefused as exc:
        return _refused(_dot_board_type(board), str(exc))
    refusal = relabel_refusal(record, fresh, _dot_board_type(board))
    return det if refusal is None else _refused(_dot_board_type(board), refusal)


def with_stored_clicks(
    params: BoardParams,
    dets: List[DetectionResult],
    frames: Sequence[int],
    imgs: Sequence[np.ndarray],
    records: Mapping[int, dict],
) -> List[DetectionResult]:
    """``dets`` with each view's stored click record applied.

    On a dot board, each view that needs clicks is labelled from its record
    (:func:`apply_clicks`). On a ChArUco board every view is labelled by its corner ids,
    and a view with a record (camera 1's datum view, whose clicks are the world frame) is
    refused when a stored click no longer snaps to the corner it was saved on
    (:func:`check_labelled_record`). ``dets[n]`` and ``imgs[n]`` are the view of frame
    ``frames[n]``.
    """
    if not records:
        return dets
    if isinstance(params, CharucoParams):
        return [
            check_labelled_record(det, records[int(frame)])
            if det.status == OK and int(frame) in records
            else det
            for det, frame in zip(dets, frames, strict=True)
        ]
    image_of = dict(zip(frames, imgs, strict=True))
    return apply_clicks(dets, frames, records, image_of.__getitem__, params.board)


def relabel_refusal(
    stored: Mapping[str, Any], fresh: Mapping[str, Any], board_type: str
) -> Optional[str]:
    """Why a re-detection's labels of the stored clicks are refused, or None when they hold.

    Each click must land on the point with the label it was stored with (a dot's drawing
    label, or a ChArUco corner's id on a ``board_type`` ChArUco board); the first that
    does not is named.
    """
    fields = CHARUCO_LABEL_FIELDS if board_type == CHARUCO else LABEL_FIELDS
    for role in CLICK_ROLES:
        was = {k: stored[role][k] for k in fields}
        now = {k: fresh[role][k] for k in fields}
        if was != now:
            return (
                f"the {ROLE_NAMES[role]} click now lands on a different "
                f"{_point_noun(board_type)}; re-click"
            )
    return None


def dropped_click_refusal(
    detection: DetectionResult, record: Mapping[str, Any]
) -> Optional[str]:
    """:data:`CLICKED_DOT_DROPPED` naming the first click of a dot-board ``record``
    whose labelled dot ``detection`` does not return, or None when it returns all three.

    The labels of a detection from clicks are read before the detector's quality check
    (:func:`clicked_record`), so a clicked dot the check dropped keeps its label in the
    record but has no point in the view.
    """
    index = np.asarray(detection.grid_indices).reshape(-1, 2)
    for role in CLICK_ROLES:
        entry = record[role]
        here = np.all(index == np.asarray(entry["index"]), axis=1)
        if detection.lattice is not None:
            here &= np.asarray(detection.lattice) == str(entry["lattice"])
        if detection.level is not None:
            here &= np.asarray(detection.level) == int(entry["level"])
        if not here.any():
            return CLICKED_DOT_DROPPED.format(role=ROLE_NAMES[role])
    return None


def labelled_by_clicks(detection: DetectionResult) -> bool:
    """True when a detected view's labels come from its clicks alone, so they count from
    its clicked origin; False when they are the board's own (fiducials, clicks that agree
    with them, or ChArUco corner ids).

    A dot-board detection names what labelled it (``DetectionResult.anchored_by``); one
    that does not raises ``ValueError``.
    """
    if detection.board_type == CharucoBoardDetector.board_type:
        return False
    if not isinstance(detection.anchored_by, str):
        raise ValueError(
            "a dot-board view's detection does not say what labelled its dots (its "
            "anchored_by); detect the view again"
        )
    return detection.anchored_by == ANCHORED_BY_CLICKS


def _places(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _pitches(n: int) -> str:
    """``1 pitch``, ``n pitches``."""
    return "1 pitch" if n == 1 else f"{n} pitches"


@dataclasses.dataclass(frozen=True)
class StereoView:
    """One view a stereo solve pairs across its two cameras.

    ``where`` names it ("view 3", "the datum view"); ``view1`` and ``view2`` are camera
    1's and camera 2's detections there, ``clicks1`` and ``clicks2`` their saved click
    records (None for a camera without one).
    """

    where: str
    view1: DetectionResult
    clicks1: Optional[Mapping[str, Any]]
    view2: DetectionResult
    clicks2: Optional[Mapping[str, Any]]


# A problem with one view: its sentence and the fields that fill it, less ``where``.
_Problem = Tuple[str, Tuple[Tuple[str, Any], ...]]


def _problem(template: str, **fields: Any) -> _Problem:
    return template, tuple(sorted(fields.items()))


@dataclasses.dataclass(frozen=True)
class _LabelMap:
    """The in-plane rigid map of board-frame mm taking one camera's labels at a view onto
    the other's: ``xy' = rotation @ xy + shift_mm``, a quarter turn about the board's z and
    a shift, on the board ``side`` both cameras see."""

    rotation: np.ndarray
    shift_mm: np.ndarray
    board: Mapping[str, Any]
    side: str

    def labels(
        self, index: np.ndarray, lattice: np.ndarray, level: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """``(index, lattice)`` of labelled dots carried through the map, each on its own
        level; None when one does not land on a site of its level's lattice."""
        board, side = self.board, self.side
        xy = board_frame_points(board, side, index, lattice, level)[:, :2]
        xy = xy @ self.rotation.T + self.shift_mm
        levels = board["sides"][side]["levels"]
        offsets = np.array(
            [levels[lv].get("offset_mm") or (0.0, 0.0) for lv in level],
            dtype=np.float64,
        ).reshape(-1, 2)
        ij = _drawing_index(board, xy, offsets)
        whole = np.rint(ij)
        if not np.allclose(ij, whole, rtol=0.0, atol=WF.AXIS_TOL_PITCH):
            return None
        names = np.array([levels[lv]["lattice"] for lv in level], dtype="<U1")
        return whole.astype(np.int64), names


def _drawing_index(
    board: Mapping[str, Any], xy: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """The drawing index (N, 2), as floats, of board-frame (x, y) mm on lattices offset by
    ``offsets`` (N, 2) mm: the inverse of ``board_frame_points``, x = off_x + i p - ox p,
    y = oy p - (off_y + j p)."""
    pitch = float(board["pitch_mm"])
    ox, oy = (float(v) for v in board.get("origin_index") or (0, 0))
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    i = (xy[:, 0] - offsets[:, 0]) / pitch + ox
    j = oy - (xy[:, 1] + offsets[:, 1]) / pitch
    return np.column_stack([i, j])


def _record_xy(record: Mapping[str, Any], board: Mapping[str, Any], side: str) -> dict:
    """Board-frame mm (x, y) of the dot each click of ``record`` is labelled with."""
    out = {}
    for role in CLICK_ROLES:
        entry = record[role]
        out[role] = board_frame_points(
            board,
            side,
            np.asarray([entry["index"]]),
            np.asarray([str(entry["lattice"])]),
            np.asarray([int(entry["level"])]),
        )[0, :2]
    return out


def _axis_unit(delta: np.ndarray, pitch: float) -> Optional[np.ndarray]:
    """The board axis unit a clicked offset runs along, None when it is along neither."""
    along = np.abs(delta) > WF.AXIS_TOL_PITCH * pitch
    if int(along.sum()) != 1:
        return None
    unit = np.zeros(2)
    k = int(np.argmax(along))
    unit[k] = float(np.sign(delta[k]))
    return unit


def _with_labels(record: Mapping[str, Any], labels: Mapping[str, Any]) -> dict:
    """``record`` with each click carrying the label its role has in ``labels`` (another
    camera's record of the same three dots); its pixels and origin_mm are kept."""
    out = copy.deepcopy(dict(record))
    for role in CLICK_ROLES:
        out[role].update({k: copy.deepcopy(labels[role][k]) for k in LABEL_FIELDS})
    return out


def _relabel_view(
    view: DetectionResult, lmap: _LabelMap, labels: Mapping[str, Any]
) -> Optional[DetectionResult]:
    """``view`` with every dot's label carried through ``lmap``; None when a dot does not
    land on its level's lattice. Its pixels and levels are kept, its board-frame points
    are those of the new labels, its ``click_labels`` (the clicked dots, which the map
    carries onto the dots of the other image's clicks) are those of ``labels``, and it is
    anchored by the tie (:data:`ANCHORED_BY_TIE`), so it counts as labelled."""
    moved = lmap.labels(view.grid_indices, view.lattice, view.level)
    if moved is None:
        return None
    index, lattice = moved
    return dataclasses.replace(
        view,
        grid_indices=index,
        lattice=lattice,
        board_local_points=board_frame_points(
            lmap.board, lmap.side, index, lattice, view.level
        ),
        anchored_by=ANCHORED_BY_TIE,
        click_labels=(
            None
            if view.click_labels is None
            else [
                {k: copy.deepcopy(labels[role][k]) for k in LABEL_FIELDS}
                for role in CLICK_ROLES
            ]
        ),
    )


def _tie_view(
    view: StereoView, camera1: int, camera2: int, params: DotBoardParams
) -> Tuple[StereoView, List[_Problem]]:
    """One view tied (:func:`tie_stereo_labels`), or the problems that refuse it."""
    clicked = (labelled_by_clicks(view.view1), labelled_by_clicks(view.view2))
    records = (view.clicks1, view.clicks2)
    if not any(clicked) and None in records:
        return view, []
    cameras = (camera1, camera2)
    if None in records:
        problems = []
        for k in (0, 1):
            if records[k] is None and clicked[k]:
                problems.append(_problem(CLICK_RECORD_MISSING, camera=cameras[k]))
            elif records[k] is None:
                problems.append(
                    _problem(CLICKS_MISSING, clicked=cameras[1 - k], other=cameras[k])
                )
        return view, problems

    # Both cameras labelled by their clicks on the same dots, or both by the board: their
    # labels must already agree. One labelled by its clicks: it takes the other's labels.
    src = None if clicked[0] == clicked[1] else (0 if clicked[0] else 1)
    tied, refusal = _tie_records(
        (view.view1, view.view2),
        records,
        (f"camera {camera1}", f"camera {camera2}"),
        src,
        params,
        "cameras",
    )
    if refusal is not None:
        return view, [_problem(_AT_VIEW, sentence=refusal)]
    if src is None:
        return view, []
    views, recs, _ = tied
    return StereoView(view.where, views[0], recs[0], views[1], recs[1]), []


# A stereo refusal is the tie's sentence at the view the solve pairs.
_AT_VIEW = "at {where}, {sentence}"
# Two click records tied: their images' detections, their records, and the label map from
# the relabelled image's labels to the other's (None when neither was relabelled).
_Tied = Tuple[List[DetectionResult], List[Mapping[str, Any]], Optional[_LabelMap]]


def _tie_records(
    views: Sequence[DetectionResult],
    records: Sequence[Mapping[str, Any]],
    names: Tuple[str, str],
    src: Optional[int],
    params: DotBoardParams,
    what: str,
) -> Tuple[Optional[_Tied], Optional[str]]:
    """Two images tied by their clicks on the same three dots, from the click records alone.

    ``views[k]`` is image ``k``'s detection, ``records[k]`` its click record, ``names[k]``
    how a refusal names it ("camera 2", "camera 2 image 4"), and ``what`` names the two
    together ("cameras", "images"). ``src`` is the image relabelled onto the other's
    labels; None checks that their labels already agree (the map from image 1's labels to
    image 0's must be the identity). Returns ``(tied, None)`` or ``(None, refusal)``:
    the images see different faces of the board, or the two records cannot be on the
    same three dots (another level, +X and +Y not along a row and a column, another
    number of pitches, opposite turns, other board labels, or dots off the board's
    lattices once relabelled).
    """
    board = params.board
    pitch = params.dot_spacing_mm

    def not_same(why: str) -> Tuple[None, str]:
        return None, _NOT_SAME_DOTS_IN.format(
            first=names[0], second=names[1], why=why, what=what
        )

    sides = (WF.side_seen(views[0], params), WF.side_seen(views[1], params))
    if sides[0] != sides[1]:
        return None, PAIR_FACES_DIFFER.format(
            first=names[0], second=names[1], side1=sides[0], side2=sides[1]
        )
    levels = tuple(int(r["origin"]["level"]) for r in records)
    if levels[0] != levels[1]:
        return not_same(
            f"the origin is on level {levels[0]} in {names[0]} and on level "
            f"{levels[1]} in {names[1]}"
        )
    xy = [_record_xy(r, board, sides[0]) for r in records]
    units = []
    for k, p in enumerate(xy):
        found = [
            _axis_unit(p[role] - p["origin"], pitch) for role in ("x_axis", "y_axis")
        ]
        if any(u is None for u in found) or float(found[0] @ found[1]) != 0.0:
            return not_same(PAIR_NOT_ALONG_AXES.format(image=names[k]))
        units.append(np.column_stack(found))
    for role in ("x_axis", "y_axis"):
        n = [int(np.rint(np.linalg.norm(p[role] - p["origin"]) / pitch)) for p in xy]
        if n[0] != n[1]:
            return not_same(
                f"the {ROLE_NAMES[role]} dot is {_pitches(n[0])} from the origin in "
                f"{names[0]} and {_pitches(n[1])} in {names[1]}"
            )

    # The map from image src's labels to the other's (image 1's onto image 0's when
    # their labels must already agree, where it must be the identity).
    s = 1 if src is None else src
    d = 1 - s
    rotation = np.rint(units[d] @ units[s].T)
    if np.linalg.det(rotation) < 0.0:
        return not_same(OPPOSITE_TURNS)
    shift = xy[d]["origin"] - rotation @ xy[s]["origin"]
    if src is None:
        same = np.array_equal(rotation, np.eye(2)) and bool(
            np.all(np.abs(shift) <= WF.AXIS_TOL_PITCH * pitch)
        )
        if not same:
            return not_same(OTHER_BOARD_LABELS)
        return (list(views), list(records), None), None
    lmap = _LabelMap(rotation, shift, board, sides[0])
    out_views = list(views)
    relabelled = _relabel_view(out_views[s], lmap, records[d])
    if relabelled is None:
        return not_same(PAIR_OFF_LATTICE.format(clicked=names[s], other=names[d]))
    out_views[s] = relabelled
    out_records = list(records)
    # The map carries image src's three dots exactly onto the other image's: their
    # origins by its shift, and +X and +Y by its turn, the same pitches out.
    out_records[s] = _with_labels(records[s], records[d])
    return (out_views, out_records, lmap), None


class TieRefused(ValueError):
    """Two images cannot be tied by their clicks; the message says which and why."""


# An image with no labelled dots cannot be tied to another.
IMAGE_NOT_DETECTED = (
    "{image} has no labelled dots ({status}: {reason}), so it cannot be tied to "
    "another image"
)


@dataclasses.dataclass(frozen=True)
class PairImage:
    """One image of a tie: its ``name`` in messages ("camera 2 image 4"), its detection,
    and its click record of the three dots (labelled with the detection's labels)."""

    name: str
    detection: DetectionResult
    clicks: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class Tie:
    """The clicked image of :func:`tie_pair`, on the labelled image's labels.

    ``image`` is the clicked image with its detection and click record relabelled (its
    detection anchored by :data:`ANCHORED_BY_TIE`), or as it was when it was labelled
    already. ``label_map`` is the map from its old labels to its new ones, None when it
    was labelled already.
    """

    image: PairImage
    label_map: Optional[_LabelMap]

    def carry(self, record: Mapping[str, Any]) -> dict:
        """Another click record on the clicked image, from its old labels to its new ones.

        A record on an image labelled already is returned as it is. ``TieRefused`` when a
        click's dot leaves the board's lattices once moved.
        """
        out = copy.deepcopy(dict(record))
        if self.label_map is None:
            return out
        for role in CLICK_ROLES:
            entry = out[role]
            moved = self.label_map.labels(
                np.asarray([entry["index"]]),
                np.asarray([str(entry["lattice"])]),
                np.asarray([int(entry["level"])]),
            )
            if moved is None:
                raise TieRefused(
                    f"the {ROLE_NAMES[role]} click of {self.image.name} is on a dot "
                    "that leaves the board's lattices once its labels are tied"
                )
            entry["index"] = [int(v) for v in moved[0][0]]
            entry["lattice"] = str(moved[1][0])
        return out


def tie_pair(
    labelled: PairImage,
    clicked: PairImage,
    params: BoardParams,
    *,
    agree: bool = False,
) -> Tie:
    """Tie ``clicked`` to ``labelled`` by their clicks on the same origin, +X and +Y dots.

    The two images can be any two: two cameras at one board position, or one camera at
    two positions. The tie reads only the two detections and click records.

    - ``clicked`` labelled by its own clicks (it counts from its clicked origin) and
      ``agree`` False: its detection and click record are relabelled onto ``labelled``'s
      labels (pixels and levels kept). Afterwards it is anchored by the tie
      (:data:`ANCHORED_BY_TIE`), so it counts as labelled and can be the labelled side of
      a later tie.
    - ``clicked`` labelled already (by the board's fiducials, or by an earlier tie), or
      ``agree`` True (the caller holds both images labelled, such as a datum whose own
      clicks set the labels): its labels must already agree with ``labelled``'s at the
      three dots, and it is returned as it is.

    ``labelled`` is taken as labelled whatever labelled it: the image whose labels are the
    ones the clicked image takes.

    Raises ``TieRefused`` naming why: a ChArUco board (:data:`CHARUCO_NOT_PAIRED`), an
    image with no labelled dots (:data:`IMAGE_NOT_DETECTED`), images that see different
    faces (:data:`PAIR_FACES_DIFFER`), or click records that cannot be on the same three
    dots (:data:`PAIR_NOT_SAME_DOTS`: another level, +X and +Y not along a row and a
    column (:data:`PAIR_NOT_ALONG_AXES`), another number of pitches, opposite turns
    (:data:`OPPOSITE_TURNS`), other board labels (:data:`OTHER_BOARD_LABELS`), or dots off
    the board's lattices once relabelled (:data:`PAIR_OFF_LATTICE`)). A wrong-dot click
    whose three dots still agree in level, pitches and turn is not seen here.
    """
    if not isinstance(params, DotBoardParams):
        raise TieRefused(CHARUCO_NOT_PAIRED)
    for image in (labelled, clicked):
        det = image.detection
        if det.status != OK:
            raise TieRefused(
                IMAGE_NOT_DETECTED.format(
                    image=image.name, status=det.status, reason=det.reason
                )
            )
    src = 1 if labelled_by_clicks(clicked.detection) and not agree else None
    tied, refusal = _tie_records(
        (labelled.detection, clicked.detection),
        (labelled.clicks, clicked.clicks),
        (labelled.name, clicked.name),
        src,
        params,
        "images",
    )
    if refusal is not None:
        raise TieRefused(refusal)
    views, records, lmap = tied
    return Tie(PairImage(clicked.name, views[1], records[1]), lmap)


# A placement's index: the clicked origin dot's column and row from the world origin dot.
PLACEMENT_INDEX_REFUSED = (
    "index must be two whole numbers [column, row], the clicked origin dot counted from "
    "the world origin dot along +X and +Y, got {value!r}"
)
# Why an image cannot be placed by its index (``TieRefused``).
WORLD_ORIGIN_NOT_A_DOT = (
    "the world origin is on no dot of the board's {side} face, which {image} sees, so its "
    "index cannot count from it"
)
PLACED_TURNS_AGAINST_THE_WORLD = (
    "the +X and +Y clicks of {image} turn the other way from the world's +X and +Y on the "
    "board; click +Y on the other side of the origin"
)
PLACED_OFF_LATTICE = (
    "{image}'s dots do not fall on the board's lattices when its clicked origin dot is "
    "placed at index {index}"
)


def check_index(value: Any) -> List[int]:
    """A placement's index as two ints; ``ValueError`` (:data:`PLACEMENT_INDEX_REFUSED`)
    when it is not two whole numbers (a bool is not one)."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(_whole(v) for v in value)
    ):
        return [int(value[0]), int(value[1])]
    raise ValueError(PLACEMENT_INDEX_REFUSED.format(value=value))


def _world_origin_dot(
    board: Mapping[str, Any], side: str, origin_board_mm: np.ndarray
) -> Optional[Tuple[np.ndarray, str]]:
    """``(drawing index, lattice)`` of the dot of ``side`` at the world origin, read on the
    first level whose lattice has a dot there (in the board's plane); None when none has."""
    for level in board["sides"][side]["levels"]:
        offset = np.asarray(level.get("offset_mm") or (0.0, 0.0), dtype=np.float64)
        ij = _drawing_index(board, origin_board_mm[:2], offset.reshape(1, 2))[0]
        whole = np.rint(ij)
        if np.allclose(ij, whole, rtol=0.0, atol=WF.AXIS_TOL_PITCH):
            return whole.astype(np.int64), str(level["lattice"])
    return None


def place_image(
    clicked: PairImage,
    rotation: np.ndarray,
    origin_board_mm: np.ndarray,
    index: Sequence[int],
    params: BoardParams,
) -> Tie:
    """Place ``clicked`` on the world grid by its clicked origin dot's ``index``.

    ``clicked`` is an image labelled by its own clicks (its labels count from its clicked
    origin) with its click record of the origin, +X and +Y dots as the user means them in
    the world. ``rotation`` and ``origin_board_mm`` are the world frame's
    (``record.WorldFrame``): the board-to-world rotation and the board-frame point of the
    world origin dot. ``index`` is the clicked origin dot's column and row counted from the
    world origin dot along +X and +Y. On a stepped board it counts within the clicked
    origin's level lattice: index (0, 0) is that lattice's dot with the world origin dot's
    drawing index.

    The image's labels are carried onto the board's as a tie carries them (a quarter turn
    and a shift of whole pitches, :func:`tie_pair`): its origin dot onto the dot the index
    names, its +X and +Y directions onto the world's. Afterwards it is anchored by the tie
    (:data:`ANCHORED_BY_TIE`), so it counts as labelled and can be the labelled side of a
    pairing. ``Tie.label_map`` is the map from its old labels to its new ones.

    Raises ``TieRefused`` naming why: a ChArUco board (:data:`CHARUCO_NOT_PLACED`), an
    image with no labelled dots (:data:`IMAGE_NOT_DETECTED`), an index that is not two
    whole numbers (:data:`PLACEMENT_INDEX_REFUSED`), the world origin on no dot of the face
    the image sees (:data:`WORLD_ORIGIN_NOT_A_DOT`), clicks that turn against the world's
    axes (:data:`PLACED_TURNS_AGAINST_THE_WORLD`), or dots off the board's lattices once
    placed (:data:`PLACED_OFF_LATTICE`). A wrong index is not seen here.
    """
    if not isinstance(params, DotBoardParams):
        raise TieRefused(CHARUCO_NOT_PLACED)
    det = clicked.detection
    if det.status != OK:
        raise TieRefused(
            IMAGE_NOT_DETECTED.format(
                image=clicked.name, status=det.status, reason=det.reason
            )
        )
    try:
        column_row = np.asarray(check_index(index), dtype=np.int64)
    except ValueError as exc:
        raise TieRefused(str(exc)) from exc
    board, pitch = params.board, params.dot_spacing_mm
    side = WF.side_seen(det, params)
    origin_dot = _world_origin_dot(
        board, side, np.asarray(origin_board_mm, dtype=np.float64)
    )
    if origin_dot is None:
        raise TieRefused(WORLD_ORIGIN_NOT_A_DOT.format(side=side, image=clicked.name))
    own = _record_xy(clicked.clicks, board, side)
    found = [
        _axis_unit(own[role] - own["origin"], pitch) for role in ("x_axis", "y_axis")
    ]
    if any(u is None for u in found) or float(found[0] @ found[1]) != 0.0:
        raise TieRefused(PAIR_NOT_ALONG_AXES.format(image=clicked.name))
    # The world's +X and +Y as board-frame in-plane units: the rows of the rotation.
    world_axes = np.asarray(rotation, dtype=np.float64)[:2, :2]
    turn = np.rint(world_axes.T @ np.column_stack(found).T)
    if np.linalg.det(turn) < 0.0:
        raise TieRefused(PLACED_TURNS_AGAINST_THE_WORLD.format(image=clicked.name))
    # The index along the world's axes, as a drawing index step: the drawing's i runs along
    # the board's x and its j against the board's y.
    along = column_row @ world_axes
    target = origin_dot[0] + np.rint([along[0], -along[1]]).astype(np.int64)
    origin = clicked.clicks["origin"]
    target_xy = board_frame_points(
        board,
        side,
        target.reshape(1, 2),
        np.asarray([str(origin["lattice"])]),
        np.asarray([int(origin["level"])]),
    )[0, :2]
    lmap = _LabelMap(turn, target_xy - turn @ own["origin"], board, side)
    # The three clicked dots' new labels: the map carries the origin dot onto the indexed
    # one, and the +X and +Y dots the same pitches out along the world's axes.
    labels = {}
    for role in CLICK_ROLES:
        entry = clicked.clicks[role]
        moved = lmap.labels(
            np.asarray([entry["index"]]),
            np.asarray([str(entry["lattice"])]),
            np.asarray([int(entry["level"])]),
        )
        if moved is None:
            break
        labels[role] = {
            "index": [int(v) for v in moved[0][0]],
            "lattice": str(moved[1][0]),
            "level": int(entry["level"]),
        }
    relabelled = (
        _relabel_view(det, lmap, labels) if len(labels) == len(CLICK_ROLES) else None
    )
    if relabelled is None:
        raise TieRefused(
            PLACED_OFF_LATTICE.format(image=clicked.name, index=column_row.tolist())
        )
    return Tie(
        PairImage(clicked.name, relabelled, _with_labels(clicked.clicks, labels)), lmap
    )


def tie_stereo_labels(
    views: Sequence[StereoView],
    camera1: int,
    camera2: int,
    params: BoardParams,
) -> List[StereoView]:
    """The views a stereo solve pairs, with the two cameras' labels tied at each.

    The solve matches the dots by their labels. A dot-board view labelled by its clicks
    alone counts from its clicked origin; the user ties it to the other camera by
    clicking the same origin, +X and +Y dots in both cameras, so the two click records
    name the same three dots:

    - both cameras labelled by clicks: their labels agree by construction, and the views
      are returned as they are;
    - one camera labelled by clicks and the other by the board's fiducials: the fiducial
      camera's clicks carry the board labels of the three dots, which fixes the quarter
      turn and shift from the clicked camera's labels to the board's; the clicked view and
      its click record are relabelled into the board's labels (pixels and levels kept);
    - both labelled by the board's fiducials: nothing to tie; when both cameras carry
      clicks there, the clicks must land on the same board labels.

    A ChArUco board's corner ids label both cameras, so its views are returned as they
    are. Raises ``ValueError`` (:data:`STEREO_LABELLING_REFUSED`) naming every view that
    cannot be tied, before any solve: a view one camera labels by clicks and the other
    camera has no clicks at (:data:`CLICKS_MISSING`), a view labelled by clicks whose
    record is gone (:data:`CLICK_RECORD_MISSING`), cameras that see opposite faces
    (:data:`FACES_DIFFER`), or two click records that cannot be the same three dots
    (:data:`NOT_SAME_DOTS`: another level, another number of pitches from the origin,
    opposite turns, other board labels, or dots off the board's lattices once moved). A
    wrong-dot click whose three dots still agree in level, pitches and turn is not seen
    here.
    """
    if not isinstance(params, DotBoardParams):
        return list(views)
    out: List[StereoView] = []
    by_problem: dict = {}
    for view in views:
        tied, problems = _tie_view(view, camera1, camera2, params)
        out.append(tied)
        for problem in problems:
            by_problem.setdefault(problem, []).append(view.where)
    if not by_problem:
        return out
    sentences = [
        template.format(where=_places(wheres), **dict(fields))
        for (template, fields), wheres in by_problem.items()
    ]
    raise ValueError(STEREO_LABELLING_REFUSED.format(problems="; ".join(sentences)))
