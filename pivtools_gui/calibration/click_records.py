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
world frame, on camera 1's datum view (:func:`labelled_record`).

A view the board's fiducials cannot label is labelled from its clicks on the drawing's
lattices with no extent: the origin dot is index (0, 0) of its level's lattice and every
other dot is counted from it, so no dot is lost off the edge of a drawing the clicks do not
place. The world position of the origin dot is the record's ``origin_mm``, applied by the
frame, never by the labels. Such labels count from that view's own clicked origin, so a
stereo pair, which matches the two cameras' dots by their labels, refuses a view one camera
labels this way (:func:`check_stereo_labelling`).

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
# world frame, on the view that sets it.
LABELLED_VIEW_NOT_FRAME = (
    "this view is labelled by the board's fiducials, and clicks on such a view are read "
    "only as the world frame, on camera 1's datum view; clear these clicks or click on the "
    "datum view"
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
# clicks alone is numbered from its own clicked origin, which nothing yet ties to the
# drawing or to the other camera's clicked origin.
STEREO_LABELLING_REFUSED = (
    "a stereo pair matches the two cameras dot for dot by their labels, and {problems}"
)
MIXED_LABELLING = (
    "at {where}, camera {fiducial} is labelled by its fiducials and camera {clicked} by "
    "clicks, so the two cameras number the same dot differently"
)
CLICKED_PAIR_UNPROVEN = (
    "at {where}, cameras {first} and {second} are both labelled by clicks, and nothing "
    "shows their clicked origins are the same dot"
)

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
) -> Tuple[DetectionResult, dict]:
    """``(detection, record)`` of one view the user clicked, from its detection without clicks.

    A dot-board view that needs clicks is detected from them (:func:`detect_clicked`, its
    image from ``load_image``) and its record holds the labels they land on. A labelled
    view (by the board's fiducials, or a ChArUco board's corner ids) keeps its detection,
    and its clicks are accepted only on the view that sets the world frame
    (``frame_view``: camera 1's datum view) as :func:`labelled_record`. A refused view,
    or clicks that cannot be read, raise ``ClicksRefused`` naming why.
    """
    if detection.status == NEEDS_CLICKS:
        det = detect_clicked(load_image(), params.board, request)
        return det, clicked_record(request, det)
    if detection.status != OK:
        raise ClicksRefused(f"the view was not detected: {detection.reason}")
    if not frame_view:
        raise ClicksRefused(
            CHARUCO_VIEW_NOT_FRAME
            if isinstance(params, CharucoParams)
            else LABELLED_VIEW_NOT_FRAME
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
        if record is None or out[n].status not in (NEEDS_CLICKS, OK):
            continue
        if out[n].status == OK:
            out[n] = check_labelled_record(out[n], record)
            continue
        request = request_from_record(record, board)
        try:
            det = detect_clicked(load_image(int(frame)), board, request)
            fresh = clicked_record(request, det)
        except ClicksRefused as exc:
            out[n] = _refused(_dot_board_type(board), str(exc))
            continue
        refusal = relabel_refusal(record, fresh, _dot_board_type(board))
        out[n] = det if refusal is None else _refused(_dot_board_type(board), refusal)
    return out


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


def check_stereo_labelling(
    pairs: Sequence[Tuple[str, DetectionResult, DetectionResult]],
    camera1: int,
    camera2: int,
) -> None:
    """Refuse a stereo pair the two cameras label differently at a view the solve pairs.

    ``pairs`` holds ``(where, camera 1's view, camera 2's view)`` for each view the stereo
    solve matches across the cameras, ``where`` naming it ("view 3"). The solve matches
    the dots by their labels, so both views must carry the board's own labels: a view
    labelled by its clicks alone counts from its clicked origin, and nothing ties that
    origin to the drawing or to the other camera's clicks. Raises ``ValueError``
    (:data:`STEREO_LABELLING_REFUSED`) naming every such view: one camera labelled by
    fiducials and the other by clicks (:data:`MIXED_LABELLING`), or both by clicks
    (:data:`CLICKED_PAIR_UNPROVEN`).
    """
    groups: dict = {}
    for where, view1, view2 in pairs:
        clicked1, clicked2 = labelled_by_clicks(view1), labelled_by_clicks(view2)
        if clicked1 and clicked2:
            key: tuple = ("both",)
        elif clicked1 or clicked2:
            key = ("mixed", camera2 if clicked1 else camera1)
        else:
            continue
        groups.setdefault(key, []).append(where)
    if not groups:
        return
    problems = []
    for key, names in groups.items():
        if key[0] == "both":
            problems.append(
                CLICKED_PAIR_UNPROVEN.format(
                    where=_places(names), first=camera1, second=camera2
                )
            )
        else:
            fiducial = key[1]
            clicked = camera2 if fiducial == camera1 else camera1
            problems.append(
                MIXED_LABELLING.format(
                    where=_places(names), fiducial=fiducial, clicked=clicked
                )
            )
    raise ValueError(STEREO_LABELLING_REFUSED.format(problems="; ".join(problems)))
