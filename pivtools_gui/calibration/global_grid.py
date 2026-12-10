"""calibration.global_grid — one global dot index across every camera and image.

The joint shared-board solve needs one GLOBAL index ``(gx, gy)`` per physical dot, the
same in every camera and image. A preset dot board's labels are its drawing's wherever its
fiducials label an image, and a ChArUco board's corner ids label every image; a custom
board's (and a preset image whose fiducials are out of view) are counted from clicks on
that image. This module ties them together:

  - **the datum**: camera 1's (the rig's lowest camera's) image at the settings' Datum
    view. Its world frame (``world_frame.resolve_frame``) is its origin / +X / +Y clicks,
    else the board's frame (a preset's drawing, ChArUco's image frame), offset by the
    typed origin. On a custom board, and on a preset no image of which its fiducials
    label, the global labels are the datum's, counted from its clicked origin.
  - **every image the board labels by itself** is placed with no clicks
    (``world_frame.frame_grid_index``).
  - **every other image** is tied to a labelled one by clicks on the same three dots in
    both (a pairing, ``click_records.tie_pair``) and relabelled onto its partner's
    labels; once tied it counts as labelled and can tie the next.

:func:`joint_walk` orders the ties for the user, :func:`detect_paired_images` detects each
image that needs clicks from the clicks that label it, and :func:`resolve_joint_grid`
applies the saved ties and places every labelled image.

What clicks cannot catch: two click sets of the same shape, both on the wrong but
mutually consistent dots, tie the two images by a whole-lattice shift. The joint solve's
per-image reprojection residual shows it; nothing here gates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from . import click_records as CR
from .detection.base import DetectionResult
from .detection.charuco import CharucoParams
from .detection.dot_board import DotBoardParams
from .detection.dots import NEEDS_CLICKS, OK
from .record import WorldFrame
from .world_frame import (
    BoardParams,
    ClickOffDot,
    FrameError,
    FrameInputError,
    GridIndexError,
    frame_grid_index,
    label_clicks,
    resolve_frame,
    stepped_board_keys,
    world_points,
)

# A view is addressed by (camera, view_index); view_index is 0-based within a camera.
ViewKey = Tuple[int, int]

# ---------------------------------------------------------------------------
# Fiducial placement and the same-three-dots walk
# ---------------------------------------------------------------------------

# An image of a multi-camera calibration: (camera, frame), the frame 1-based as shown.
ImageKey = Tuple[int, int]

# What a walk step does: set the world frame on camera 1's datum image, tie an image to
# another camera's at the same board position, or tie it to the same camera's image at
# another board position (the board moved between them).
WALK_DATUM = "datum"
WALK_SAME_POSITION = "same_position"
WALK_MOVED_BOARD = "moved_board"


@dataclass(frozen=True)
class WalkStep:
    """One step of :func:`joint_walk`.

    ``image`` is the image the step ties, ``kind`` one of :data:`WALK_DATUM`,
    :data:`WALK_SAME_POSITION` and :data:`WALK_MOVED_BOARD`. ``partner`` is the image it is
    tied to: its saved pairing's partner when it has one that is labelled or tied by then,
    else the walk's proposal; None when it needs none (a datum the board or its clicks
    label) or none can be proposed. ``candidates`` is every eligible partner: labelled or
    tied images at the same board position (any camera), then the same camera's labelled or
    tied images at other positions, nearest frame first.
    """

    step: int
    image: ImageKey
    kind: str
    partner: Optional[ImageKey]
    candidates: List[ImageKey]


def _image_detection(
    detections_by_cam: Dict[int, Sequence[DetectionResult]], key: ImageKey
) -> Optional[DetectionResult]:
    """The detection of image ``key``, None when its camera has no such frame."""
    views = detections_by_cam.get(key[0], ())
    return views[key[1] - 1] if 1 <= key[1] <= len(views) else None


def _labels_are_the_datums(
    board_labelled: Collection[ImageKey], board_params: BoardParams
) -> bool:
    """True when the global labels are the datum's, counted from its clicked origin: on a
    dot board no image of which (``board_labelled``, the images left in the solve that the
    board labels by itself) carries the board's own labels. Always so on a custom dot
    board; on a preset, when its fiducials label no image, so the datum's clicks label it
    as they label a single camera's view that needs them. False on a ChArUco board, whose
    corner ids are the labels."""
    return not isinstance(board_params, CharucoParams) and not board_labelled


def _labelled_by_board(
    det: Optional[DetectionResult], board_params: BoardParams
) -> bool:
    """True when the board labels the image by itself: a detected ChArUco view (its
    corner ids), or a dot-board view its fiducials labelled. A view labelled by clicks, or
    tied by them to another, is not."""
    if det is None or det.status != OK:
        return False
    if isinstance(board_params, CharucoParams):
        return True
    return not CR.labelled_by_clicks(det) and det.anchored_by != CR.ANCHORED_BY_TIE


def pairing_images(pairing: Mapping[str, Any]) -> Tuple[ImageKey, ImageKey]:
    """The two images of a stored pairing ``{a: {camera, frame, clicks}, b: {...}}``."""
    return tuple(
        (int(pairing[side]["camera"]), int(pairing[side]["frame"]))
        for side in ("a", "b")
    )


def joint_walk(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
) -> List[WalkStep]:
    """The order in which a multi-camera calibration's images are tied, with each step's
    partner and its eligible partners.

    Every image the board labels (its fiducials, or a ChArUco board's corner ids) is
    placed with no clicks. Every other image is tied by clicking the same three dots in it
    and in a partner that is labelled or already tied:

    1. **The datum**: camera 1's (the rig's lowest camera's) image at ``datum_frame``
       (1-based). The board or the datum's clicks label it; on a drawing with fiducials a
       datum the fiducials miss is tied like any other image (to a labelled camera at its
       position, else by a moved-board link from camera 1 at the nearest labelled position).
    2. **The datum's board position**: each other camera there pairs with its anchor (the
       datum, or the labelled camera the datum pairs with).
    3. **Each remaining position**, nearest frame to the datum first (the lower frame
       first at equal distance). Its anchor is the lowest camera the board labels there;
       otherwise one moved-board link: a saved one, else the camera whose same-camera
       labelled or tied image is nearest (then the lower camera, then the lower frame).
       Every other camera there pairs with the anchor.

    The walk assumes each earlier step done: a step's partner and candidates count every
    image an earlier step ties. Skipped images (``[camera, frame]``) have no step, and a
    skipped anchor skips the rest of its position. Images that were not detected (neither
    ok nor needing clicks) have no step. A pure function of its arguments.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    n_frames = max(len(v) for v in detections_by_cam.values())
    frames = range(1, n_frames + 1)
    skip = {(int(c), int(f)) for c, f in skipped}
    keys = [pairing_images(p) for p in pairings]

    def eligible(k: ImageKey) -> bool:
        det = _image_detection(detections_by_cam, k)
        return det is not None and det.status in (OK, NEEDS_CLICKS)

    placed = {
        (c, f)
        for c in cams
        for f in frames
        if (c, f) not in skip
        and _labelled_by_board(
            _image_detection(detections_by_cam, (c, f)), board_params
        )
    }
    if _labels_are_the_datums(placed, board_params):
        placed.add(datum)

    def candidates(k: ImageKey) -> List[ImageKey]:
        c, f = k
        same_position = [(c2, f) for c2 in cams if c2 != c and (c2, f) in placed]
        moved = [(c, g) for g in frames if g != f and (c, g) in placed]
        return same_position + sorted(moved, key=lambda m: (abs(m[1] - f), m[1]))

    def saved_partner(k: ImageKey) -> Optional[ImageKey]:
        for a, b in keys:
            if k == a and b in placed:
                return b
            if k == b and a in placed:
                return a
        return None

    steps: List[WalkStep] = []

    def add(k: ImageKey, role: str, proposal: Optional[ImageKey], datum_step=False):
        settled = datum_step and k in placed  # a datum the board or its clicks label
        partner = None if settled else (saved_partner(k) or proposal)
        if datum_step:
            kind = WALK_DATUM
        elif partner is None:
            kind = role
        else:
            kind = WALK_MOVED_BOARD if partner[1] != k[1] else WALK_SAME_POSITION
        cands = [] if settled else candidates(k)
        steps.append(WalkStep(len(steps) + 1, k, kind, partner, cands))
        placed.add(k)

    def nearest_same_camera(k: ImageKey) -> Optional[ImageKey]:
        same = [(k[0], g) for g in frames if g != k[1] and (k[0], g) in placed]
        return min(same, key=lambda m: (abs(m[1] - k[1]), m[1])) if same else None

    def moved_board_anchor(
        f: int, members: List[ImageKey]
    ) -> Tuple[Optional[ImageKey], Optional[ImageKey]]:
        for a, b in keys:
            for x, y in ((a, b), (b, a)):
                if x in members and y[0] == x[0] and y[1] != f and y in placed:
                    return x, y
        best = None
        for m in members:
            near = nearest_same_camera(m)
            if near is not None:
                score = (abs(near[1] - f), m[0], near[1])
                if best is None or score < best[0]:
                    best = (score, m, near)
        if best is not None:
            return best[1], best[2]
        return (members[0], None) if members else (None, None)

    def members(f: int) -> List[ImageKey]:
        return [(c, f) for c in cams if eligible((c, f))]

    def pair_with_anchor(f: int, anchor: ImageKey) -> None:
        for m in members(f):
            if m != anchor and m not in placed and m not in skip:
                add(m, WALK_SAME_POSITION, anchor)

    # 1-2. The datum, then the rest of its board position.
    if datum in placed:
        anchor = datum
        add(datum, WALK_DATUM, None, datum_step=True)
    else:
        labelled_here = [m for m in members(datum[1]) if m in placed]
        anchor = labelled_here[0] if labelled_here else datum
        proposal = anchor if labelled_here else nearest_same_camera(datum)
        add(datum, WALK_DATUM, proposal, datum_step=True)
    pair_with_anchor(datum[1], anchor)

    # 3. Every other board position, nearest the datum first.
    for f in sorted(
        (g for g in frames if g != datum[1]), key=lambda g: (abs(g - datum[1]), g)
    ):
        here = members(f)
        labelled_here = [m for m in here if m in placed]
        if labelled_here:
            anchor = labelled_here[0]
        else:
            anchor, link = moved_board_anchor(f, here)
            if anchor is None or anchor in skip:
                continue
            add(anchor, WALK_MOVED_BOARD, link)
        pair_with_anchor(f, anchor)
    return steps


def images_a_skip_skips(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    image: ImageKey,
) -> List[ImageKey]:
    """The images a skip of ``image`` leaves out: its whole board position, every camera's
    image there, when it is that position's anchor tied by a moved-board link (the first
    :func:`joint_walk` step there, so no image there is labelled by itself and the others
    pair with it); otherwise ``image`` alone."""
    at_position = [
        s
        for s in joint_walk(
            detections_by_cam, board_params, datum_frame, pairings, skipped
        )
        if s.image[1] == image[1]
    ]
    if (
        at_position
        and at_position[0].image == image
        and at_position[0].kind == WALK_MOVED_BOARD
    ):
        return [
            (c, image[1])
            for c in sorted(int(c) for c in detections_by_cam)
            if _image_detection(detections_by_cam, (c, image[1])) is not None
        ]
    return [image]


def pairings_tied_through(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    removed: int,
) -> List[int]:
    """The indices of the pairings that tie nothing once pairing ``removed`` is gone.

    A pairing ties when one of its images is labelled: by the board itself (or, where the
    datum's clicks give the labels, the datum), or by an earlier tie. Each pairing listed
    had such an image with pairing ``removed`` and has none without it. A pairing with a
    skipped image ties nothing either way.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    skip = {(int(c), int(f)) for c, f in skipped}
    keys = [pairing_images(p) for p in pairings]
    by_board = {
        (c, f)
        for c in cams
        for f in range(1, len(detections_by_cam[c]) + 1)
        if (c, f) not in skip
        and _labelled_by_board(
            _image_detection(detections_by_cam, (c, f)), board_params
        )
    }
    roots = by_board | (
        {datum} if _labels_are_the_datums(by_board, board_params) else set()
    )
    live = [i for i, (a, b) in enumerate(keys) if a not in skip and b not in skip]

    def tied(without: Optional[int]) -> set:
        labelled = set(roots)
        grew = True
        while grew:
            grew = False
            for i in live:
                a, b = keys[i]
                if i != without and (a in labelled) != (b in labelled):
                    labelled |= {a, b}
                    grew = True
        return labelled

    before, after = tied(None), tied(removed)
    return [
        i
        for i in live
        if i != removed
        and (keys[i][0] in before or keys[i][1] in before)
        and not (keys[i][0] in after or keys[i][1] in after)
    ]


# How an image came by its global labels (a per-image row's ``labelled_by``).
LABELLED_BY_FIDUCIALS = "fiducials"
LABELLED_BY_DATUM_CLICKS = "datum_clicks"
LABELLED_BY_PAIRING = "pairing"
LABELLED_BY_SKIPPED = "skipped"
LABELLED_BY_NONE = "unlabelled"

# Refusals of a multi-camera labelling, each one plain sentence naming the images.
NEITHER_LABELLED = (
    "neither {first} nor {second} is labelled (by the board's fiducials, the datum's "
    "clicks or an earlier pairing), so clicks on the same dots in both cannot tie them; "
    "pair one of them with a labelled image first"
)
PAIRING_REFUSED = "the pairing of {first} and {second} is refused: {why}"
NO_SUCH_IMAGE = "{what} names {image}, which the rig does not have"
DATUM_MISSING = (
    "camera {camera} has no image {frame}, the datum image; choose a datum image camera "
    "{camera} has"
)
DATUM_SKIPPED = (
    "camera {camera} image {frame} is the datum image, which sets the world frame, so it "
    "cannot be skipped; unskip it or choose another datum image"
)
DATUM_UNLABELLED = (
    "camera {camera} image {frame}, the datum image, is not labelled: the board's "
    "fiducials do not label it and no pairing ties it to a labelled image; pair it with one"
)
DATUM_FRAME_REFUSED = (
    "camera {camera} image {frame}, the datum image, cannot set the world frame: {why}"
)
# Why an image is left out of the solve (a per-image row's ``reason``).
CLICKS_ALONE = "labelled by its clicks alone; pair it with a labelled image"
PARTNER_SKIPPED = "its pairing partner {partner} is skipped"
SKIPPED = "skipped"


@dataclass(frozen=True)
class ImageLabel:
    """How one image of a multi-camera calibration is labelled: a per-image row.

    ``status`` is its detection's status (after any detection from clicks), and
    ``labelled_by`` one of :data:`LABELLED_BY_FIDUCIALS` (the board's fiducials, or a
    ChArUco board's corner ids), :data:`LABELLED_BY_DATUM_CLICKS` (a custom board's datum,
    labelled by its own clicks), :data:`LABELLED_BY_PAIRING`, :data:`LABELLED_BY_SKIPPED`
    and :data:`LABELLED_BY_NONE`. ``partner`` is the image a pairing tied it to and
    ``moved_board`` whether that partner is at another board position. ``n`` is its dot
    count, and ``reason`` why it is left out ("" when it is placed).
    """

    camera: int
    frame: int
    status: str
    labelled_by: str
    partner: Optional[ImageKey]
    moved_board: bool
    n: int
    reason: str


@dataclass
class JointGrid:
    """A multi-camera calibration's global labels (:func:`resolve_joint_grid`).

    ``index[(camera, view)]`` (``view`` 0-based, as the joint solve keys it) is row-aligned
    with that image's detection in ``detections_by_cam``, one key per dot. On a flat board
    it is (N, 2): each dot's world (X, Y) less ``frame.origin_mm``, in pitches. On a
    stepped board it is (N, 4), the dot's drawing label
    (``world_frame.stepped_board_keys``), and ``points[(camera, view)]`` (N, 3) is each
    dot's drawing position under the frame, world mm, each level at its own height;
    ``points`` is empty on a flat board, whose dots sit at ``index * pitch + origin_mm``,
    z = 0. ``detections_by_cam`` holds every image as it is labelled (a tied image
    relabelled onto its partner's labels, pixels kept). ``frame`` is None when camera 1's
    datum image cannot set one, and ``index`` is then empty. ``images`` is one row per
    image; ``errors`` every refusal, each one sentence.
    """

    index: Dict[ViewKey, np.ndarray]
    frame: Optional[WorldFrame]
    detections_by_cam: Dict[int, List[DetectionResult]]
    images: List[ImageLabel]
    errors: List[str]
    points: Dict[ViewKey, np.ndarray]


def _image_name(key: ImageKey) -> str:
    return f"camera {key[0]} image {key[1]}"


def _snapped_record(det: DetectionResult, record: Mapping[str, Any]) -> dict:
    """``record``'s clicks snapped onto ``det``'s current labels (``ClickOffDot`` when a
    click is off every point): a labelled image's clicks are read by their pixels, so a
    tied image's clicks carry its tied labels whatever labels they were saved with."""
    px = {role: record[role]["px"] for role in CR.CLICK_ROLES}
    return label_clicks(det, px, record.get("origin_mm"))


def _labelling_record(
    det: DetectionResult, record: Mapping[str, Any], board: Mapping[str, Any]
) -> dict:
    """The click record an image was detected from, with the labels its detection gave
    the clicks; ``ClicksRefused`` (``ClickOffDot`` for a click off every dot) when the
    detection was not made from these clicks.

    Labels alone cannot tell: every detection from clicks counts from its clicked origin,
    so three clicks of the same shape on other dots carry the same labels. Each click's
    pixel must also snap to the dot the detection's own click labelled."""
    fresh = CR.clicked_record(CR.request_from_record(record, board), det)
    refusal = CR.relabel_refusal(record, fresh, det.board_type)
    if refusal is None:
        refusal = CR.relabel_refusal(
            fresh, _snapped_record(det, record), det.board_type
        )
    if refusal is not None:
        raise CR.ClicksRefused(refusal)
    return fresh


def resolve_joint_grid(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    origin_mm: Optional[Sequence[float]],
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
) -> JointGrid:
    """The global labels of a multi-camera calibration, placed under camera 1's world frame.

    Parameters
    ----------
    detections_by_cam : ``{camera: [DetectionResult per frame]}``, each image that needs
        clicks already detected from them (:func:`detect_paired_images`).
    board_params : the detector's board (``DotBoardParams`` or ``CharucoParams``).
    datum_frame : the settings' datum view (1-based); the datum image is the rig's lowest
        camera's image there.
    datum_clicks : the datum image's stored click record (origin, +X, +Y, origin_mm), or
        None. It overrides the frame, and on a custom board it labels the datum.
    origin_mm : the typed world X, Y of the origin, for a datum without clicks.
    pairings : ``[{a: {camera, frame, clicks}, b: {...}}]``, frames 1-based, each side's
        clicks the stored click record of the same three dots.
    skipped : ``[[camera, frame]]``, images left out.

    The labels are the board's own on a drawing with fiducials (and a ChArUco board's
    corner ids), and the datum's, counted from its clicked origin, on a custom dot board.
    Every image the board labels is labelled with no clicks. Each pairing ties an image to
    a labelled one (:func:`click_records.tie_pair`), in dependency order, so a tied image
    can label the next; one whose images are both labelled checks they agree. An image is
    tied by its first pairing; its clicks in a later one are read on its labels by their
    pixels. A preset datum labelled by its clicks is tied like any other image, and its
    clicks are carried onto the board's labels with it, so the frame they set stays on the
    dots they were clicked on. The frame is ``world_frame.resolve_frame`` on the datum:
    its clicks, else the drawing's frame (a preset) or the image frame (ChArUco), with the
    typed ``origin_mm``. Every labelled image is then placed by
    ``world_frame.frame_grid_index``.

    Never raises for a refusal: each is a sentence in ``errors`` (and the image's row
    ``reason``), and the images it leaves unlabelled are left out. A pairing with a
    skipped image ties nothing. An image left unlabelled with no refusal (not paired,
    not detected) is left out with its reason, not an error.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    charuco = isinstance(board_params, CharucoParams)
    board = None if charuco else board_params.board
    skip = {(int(c), int(f)) for c, f in skipped}
    current = {
        (c, f + 1): det for c in cams for f, det in enumerate(detections_by_cam[c])
    }
    errors: List[str] = []
    reason: Dict[ImageKey, str] = {}
    for k in sorted(skip - set(current)):
        errors.append(NO_SUCH_IMAGE.format(what="a skip", image=_image_name(k)))

    labelled: Dict[ImageKey, str] = {
        k: LABELLED_BY_FIDUCIALS
        for k, det in current.items()
        if k not in skip and _labelled_by_board(det, board_params)
    }
    partner: Dict[ImageKey, ImageKey] = {}
    datums_labels = _labels_are_the_datums(labelled, board_params)

    # The datum image and its click record.
    datum_det = current.get(datum)
    datum_record: Optional[dict] = None
    # The datum cannot set a frame: missing, skipped, its clicks refused, or a typed origin
    # beside its clicks.
    frame_blocked = datum_det is None or datum in skip
    if datum_det is None:
        errors.append(DATUM_MISSING.format(camera=datum[0], frame=datum[1]))
    elif datum in skip:
        errors.append(DATUM_SKIPPED.format(camera=datum[0], frame=datum[1]))
    elif datum_clicks is not None and datum_det.status == OK:
        try:
            if CR.labelled_by_clicks(datum_det):
                datum_record = _labelling_record(datum_det, datum_clicks, board)
                if datums_labels:
                    labelled[datum] = LABELLED_BY_DATUM_CLICKS
            else:
                datum_record = _snapped_record(datum_det, datum_clicks)
        except (CR.ClicksRefused, ClickOffDot) as exc:
            frame_blocked = True
            errors.append(
                DATUM_FRAME_REFUSED.format(camera=datum[0], frame=datum[1], why=exc)
            )
    if datum_clicks is not None and origin_mm is not None:
        errors.append(CR.TYPED_ORIGIN_BESIDE_CLICKS)
        frame_blocked = True

    # Pairings, in dependency order.
    if charuco and pairings:
        errors.append(CR.CHARUCO_NOT_PAIRED)
    live = []
    for i, p in enumerate([] if charuco else pairings):
        keys = pairing_images(p)
        missing = [k for k in keys if k not in current]
        for k in missing:
            errors.append(NO_SUCH_IMAGE.format(what="a pairing", image=_image_name(k)))
        if missing:
            continue
        a, b = keys
        if a in skip or b in skip:
            for k, other in ((a, b), (b, a)):
                if other in skip and k not in skip:
                    reason.setdefault(
                        k, PARTNER_SKIPPED.format(partner=_image_name(other))
                    )
            continue
        live.append(i)
    first_pairing: Dict[ImageKey, int] = {}
    for i in live:
        for k in pairing_images(pairings[i]):
            first_pairing.setdefault(k, i)
    if datum_record is not None:
        first_pairing.pop(datum, None)  # the datum was detected from its own clicks

    pending = list(live)
    while pending:
        progressed = False
        for i in list(pending):
            p = pairings[i]
            (a, b), sides = pairing_images(p), (p["a"], p["b"])
            if a not in labelled and b not in labelled:
                continue
            pending.remove(i)
            progressed = True
            lk, ok_ = (a, b) if a in labelled else (b, a)
            l_side, o_side = (sides[0], sides[1]) if lk == a else (sides[1], sides[0])
            o_det = current[ok_]
            try:
                l_rec = _snapped_record(current[lk], l_side["clicks"])
                if (
                    ok_ not in labelled
                    and first_pairing.get(ok_) == i
                    and o_det.status == OK
                    and CR.labelled_by_clicks(o_det)
                ):
                    o_rec = _labelling_record(o_det, o_side["clicks"], board)
                elif o_det.status == OK:
                    o_rec = _snapped_record(o_det, o_side["clicks"])
                else:
                    o_rec = dict(o_side["clicks"])
                tie = CR.tie_pair(
                    CR.PairImage(_image_name(lk), current[lk], l_rec),
                    CR.PairImage(_image_name(ok_), o_det, o_rec),
                    board_params,
                )
                if ok_ == datum and datum_record is not None and ok_ not in labelled:
                    datum_record = tie.carry(datum_record)
            except (CR.TieRefused, CR.ClicksRefused, ClickOffDot) as exc:
                errors.append(
                    PAIRING_REFUSED.format(
                        first=_image_name(a), second=_image_name(b), why=exc
                    )
                )
                if ok_ not in labelled:
                    reason[ok_] = str(exc)
                continue
            if ok_ not in labelled:
                current[ok_] = tie.image.detection
                labelled[ok_] = LABELLED_BY_PAIRING
                partner[ok_] = lk
        if not progressed:
            break
    for i in pending:
        a, b = pairing_images(pairings[i])
        errors.append(
            NEITHER_LABELLED.format(first=_image_name(a), second=_image_name(b))
        )

    # The world frame, from the datum.
    frame: Optional[WorldFrame] = None
    if not frame_blocked:
        if datum not in labelled and not datums_labels:
            errors.append(DATUM_UNLABELLED.format(camera=datum[0], frame=datum[1]))
        else:
            try:
                frame = (
                    resolve_frame(current[datum], board_params, datum_record)
                    if datum_record is not None
                    else resolve_frame(current[datum], board_params, None, origin_mm)
                )
            except (FrameError, FrameInputError) as exc:
                errors.append(
                    DATUM_FRAME_REFUSED.format(camera=datum[0], frame=datum[1], why=exc)
                )

    # Every labelled image, placed under the frame: a flat board on its world grid, a
    # stepped board by its drawing labels at its drawing positions.
    index: Dict[ViewKey, np.ndarray] = {}
    points: Dict[ViewKey, np.ndarray] = {}
    unplaced: Dict[ImageKey, str] = {}
    stepped = isinstance(board_params, DotBoardParams) and board_params.stepped
    if frame is not None:
        for k in sorted(labelled):
            view = (k[0], k[1] - 1)
            if stepped:
                index[view] = stepped_board_keys(current[k])
                points[view] = world_points(frame, current[k], board_params)
                continue
            try:
                index[view] = frame_grid_index(frame, current[k], board_params)
            except GridIndexError as exc:
                errors.append(f"{_image_name(k)}: {exc}")
                unplaced[k] = str(exc)

    rows = []
    for k in sorted(current):
        det = current[k]
        if k in skip:
            how, why = LABELLED_BY_SKIPPED, SKIPPED
        elif k in labelled:
            # Labelled, so its row says how; a reason only when it could not be placed.
            how, why = labelled[k], unplaced.get(k, "")
        else:
            how = LABELLED_BY_NONE
            if k in reason:
                why = reason[k]
            elif det.status == OK:
                why = CLICKS_ALONE
            else:
                why = det.reason
        mate = partner.get(k) if how == LABELLED_BY_PAIRING else None
        rows.append(
            ImageLabel(
                camera=k[0],
                frame=k[1],
                status=det.status,
                labelled_by=how,
                partner=mate,
                moved_board=mate is not None and mate[1] != k[1],
                n=int(len(det.image_points)),
                reason=why,
            )
        )
    return JointGrid(
        index=index,
        frame=frame,
        detections_by_cam={
            c: [current[(c, f + 1)] for f in range(len(detections_by_cam[c]))]
            for c in cams
        },
        images=rows,
        errors=errors,
        points=points,
    )


def detect_paired_images(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    load_image: Callable[[int, int], np.ndarray],
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    pairings: Sequence[Mapping[str, Any]],
) -> Dict[int, List[DetectionResult]]:
    """``detections_by_cam`` with each image that needs clicks detected from the clicks
    that label it, for :func:`resolve_joint_grid`.

    The rig's lowest camera's image at ``datum_frame`` is detected from ``datum_clicks``,
    and every other image that needs clicks from its first pairing's clicks on it
    (``click_records.apply_clicks``, ``load_image(camera, frame)`` giving its image, frames
    1-based); a click that now lands on another dot refuses the image, naming the click.
    A datum the board labels keeps its labels, and its clicks must still snap to the dots
    they were saved on (``click_records.check_labelled_record``). Every other image is
    returned as it is, and only the images detected are loaded.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    records: Dict[int, Dict[int, Mapping[str, Any]]] = {}
    if datum_clicks is not None:
        records[cams[0]] = {int(datum_frame): datum_clicks}
    for p in pairings:
        for side in ("a", "b"):
            key = (int(p[side]["camera"]), int(p[side]["frame"]))
            det = _image_detection(detections_by_cam, key)
            if det is not None and det.status == NEEDS_CLICKS:
                records.setdefault(key[0], {}).setdefault(key[1], p[side]["clicks"])
    out: Dict[int, List[DetectionResult]] = {}
    for cam in cams:
        dets = list(detections_by_cam[cam])
        frames = list(range(1, len(dets) + 1))
        recs = records.get(cam, {})
        if isinstance(board_params, CharucoParams):
            out[cam] = [
                CR.check_labelled_record(det, recs[f])
                if det.status == OK and f in recs
                else det
                for det, f in zip(dets, frames, strict=True)
            ]
            continue
        out[cam] = CR.apply_clicks(
            dets,
            frames,
            recs,
            lambda frame, cam=cam: load_image(cam, frame),
            board_params.board,
        )
    return out
