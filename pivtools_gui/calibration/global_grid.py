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
    labels; once tied it counts as labelled and can tie the next. The user picks the
    order and the partner: any labelled image, any camera, any board position.

:func:`tie_candidates` lists each image still needing a tie with the images it can be
tied to now, :func:`detect_paired_images` detects each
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
# Fiducial placement and the same-three-dots ties
# ---------------------------------------------------------------------------

# An image of a multi-camera calibration: (camera, frame), the frame 1-based as shown.
ImageKey = Tuple[int, int]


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


def placement_image(placement: Mapping[str, Any]) -> ImageKey:
    """The image of a stored placement ``{camera, frame, clicks, index}``."""
    return int(placement["camera"]), int(placement["frame"])


def _placed_images(
    placements: Sequence[Mapping[str, Any]],
    board_params: BoardParams,
    images: Collection[ImageKey],
) -> set:
    """The images of ``images`` a placement places; none on a ChArUco board."""
    if isinstance(board_params, CharucoParams):
        return set()
    return {placement_image(p) for p in placements} & set(images)


def _rig_images(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
) -> List[ImageKey]:
    """Every image of the rig, sorted by (camera, frame)."""
    return [
        (c, f)
        for c in sorted(int(c) for c in detections_by_cam)
        for f in range(1, len(detections_by_cam[c]) + 1)
    ]


def _labelled_by_board_images(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    skip: Collection[ImageKey],
) -> set:
    """The images left in the solve that the board labels by itself."""
    return {
        k
        for k in _rig_images(detections_by_cam)
        if k not in skip
        and _labelled_by_board(_image_detection(detections_by_cam, k), board_params)
    }


def _tied_from(
    roots: Collection[ImageKey],
    keys: Sequence[Tuple[ImageKey, ImageKey]],
    live: Collection[int],
) -> set:
    """``roots`` and every image the ``live`` pairings tie to them, in any order: a
    pairing with one image labelled labels the other."""
    labelled = set(roots)
    grew = True
    while grew:
        grew = False
        for i in live:
            a, b = keys[i]
            if (a in labelled) != (b in labelled):
                labelled |= {a, b}
                grew = True
    return labelled


def tie_candidates(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    *,
    placements: Sequence[Mapping[str, Any]],
) -> Dict[ImageKey, List[ImageKey]]:
    """Each image that still needs a tie, with every image it can be tied to now.

    An image is labelled now by the board (its fiducials, or a ChArUco board's corner
    ids), by the datum's clicks (``datum_clicks``, where the global labels are the
    datum's: a custom dot board, or a preset whose fiducials label no image), by a
    placement (``placements``, its index from the world origin dot), or by a pairing with
    an image labelled now, in whatever order the pairings were saved. Every detected image
    (ok or needing clicks) that is not labelled now and not skipped needs a tie, except
    the datum where the labels are the datum's: its own clicks label it.

    The key is an image needing a tie, ``(camera, frame)`` with the frame 1-based; its value
    every image labelled now, any camera, any board position, sorted by (camera, frame).
    The user picks the partner; the order is not a suggestion. A pairing with a skipped or
    undetected image ties nothing, and a placement of one places nothing. The clicks are
    not checked here: a pairing or a placement whose clicks refuse counts as labelling its
    image, and ``resolve_joint_grid`` reports the refusal. A pure function of its
    arguments.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    skip = {(int(c), int(f)) for c, f in skipped}

    def detected(k: ImageKey) -> bool:
        det = _image_detection(detections_by_cam, k)
        return det is not None and det.status in (OK, NEEDS_CLICKS)

    eligible = [
        k for k in _rig_images(detections_by_cam) if k not in skip and detected(k)
    ]
    roots = _labelled_by_board_images(detections_by_cam, board_params, skip)
    datums_labels = _labels_are_the_datums(roots, board_params)
    if datums_labels and datum_clicks is not None and datum in eligible:
        roots.add(datum)
    roots |= _placed_images(placements, board_params, eligible)
    keys = [pairing_images(p) for p in pairings]
    live = [i for i, (a, b) in enumerate(keys) if a in eligible and b in eligible]
    labelled = _tied_from(roots, keys, live)
    needing = [
        k for k in eligible if k not in labelled and not (datums_labels and k == datum)
    ]
    labelled_now = sorted(labelled)
    return {k: [m for m in labelled_now if m != k] for k in needing}


def _ties_lost(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    placed_before: Collection[ImageKey],
    placed_after: Collection[ImageKey],
    removed: Optional[int],
) -> List[int]:
    """The indices of the live pairings that tie with the images ``placed_before`` and
    every pairing, and tie nothing with the images ``placed_after`` and every pairing but
    ``removed`` (None: every pairing). Pairing ``removed`` is not listed."""
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    skip = {(int(c), int(f)) for c, f in skipped}
    keys = [pairing_images(p) for p in pairings]
    by_board = _labelled_by_board_images(detections_by_cam, board_params, skip)
    roots = by_board | (
        {datum} if _labels_are_the_datums(by_board, board_params) else set()
    )
    live = [i for i, (a, b) in enumerate(keys) if a not in skip and b not in skip]
    before = _tied_from(roots | (set(placed_before) - skip), keys, live)
    after = _tied_from(
        roots | (set(placed_after) - skip), keys, [i for i in live if i != removed]
    )
    return [
        i
        for i in live
        if i != removed
        and (keys[i][0] in before or keys[i][1] in before)
        and not (keys[i][0] in after or keys[i][1] in after)
    ]


def pairings_tied_through(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    removed: int,
    *,
    placements: Sequence[Mapping[str, Any]],
) -> List[int]:
    """The indices of the pairings that tie nothing once pairing ``removed`` is gone.

    A pairing ties when one of its images is labelled: by the board itself (or, where the
    datum's clicks give the labels, the datum), by a placement (``placements``), or by an
    earlier tie. Each pairing listed had such an image with pairing ``removed`` and has
    none without it. A pairing with a skipped image ties nothing either way.
    """
    placed = _placed_images(placements, board_params, _rig_images(detections_by_cam))
    return _ties_lost(
        detections_by_cam,
        board_params,
        datum_frame,
        pairings,
        skipped,
        placed,
        placed,
        removed,
    )


def pairings_tied_through_placement(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    *,
    placements: Sequence[Mapping[str, Any]],
    removed: ImageKey,
) -> List[int]:
    """The indices of the pairings that tie nothing once the placement of image
    ``removed`` (``(camera, frame)``, frame 1-based) is gone: each had an image labelled
    (by the board, the datum's clicks, a placement or an earlier tie) with it, and has none
    without it. A pairing with a skipped image ties nothing either way."""
    placed = _placed_images(placements, board_params, _rig_images(detections_by_cam))
    return _ties_lost(
        detections_by_cam,
        board_params,
        datum_frame,
        pairings,
        skipped,
        placed,
        placed - {tuple(removed)},
        None,
    )


# How an image came by its global labels (a per-image row's ``labelled_by``).
LABELLED_BY_FIDUCIALS = "fiducials"
LABELLED_BY_DATUM_CLICKS = "datum_clicks"
LABELLED_BY_PAIRING = "pairing"
LABELLED_BY_PLACED = "placed"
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
# A datum image the detector found no board in (no dots, or a ChArUco view without its
# corners): neither clicks nor a pairing can label it.
DATUM_NOT_DETECTED = (
    "camera {camera} image {frame}, the datum image, was not detected ({why}), so nothing "
    "can label it; choose another Datum view"
)
DATUM_FRAME_REFUSED = (
    "camera {camera} image {frame}, the datum image, cannot set the world frame: {why}"
)
# Refusals of a placement (an image placed by its clicked origin dot's index).
PLACEMENT_REFUSED = "the placement of {image} is refused: {why}"
PLACED_LABELLED = (
    "{image} is labelled by the board's fiducials, so it is not placed by an index: "
    "remove its placement"
)
PLACED_DATUM_WITH_CLICKS = (
    "{image} is the datum image, and its clicks set the world frame its index would count "
    "from, so it cannot also be placed: clear its datum clicks (the board's drawing then "
    "sets the frame) or its placement"
)
PLACED_AND_TIED = (
    "{image} is placed by its index and tied by a pairing to {partner}, which is labelled "
    "without it, so two things would label it: remove the placement or the pairing"
)
PLACEMENT_WITHOUT_FRAME = (
    "{image} is placed by its index from the world origin dot, and the datum image sets "
    "no world frame for it to count from"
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
    labelled by its own clicks), :data:`LABELLED_BY_PAIRING`, :data:`LABELLED_BY_PLACED`
    (its clicked origin dot's index), :data:`LABELLED_BY_SKIPPED` and
    :data:`LABELLED_BY_NONE`. ``partner`` is the image a pairing tied it to and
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


def _lead(template: str, field: str, **known: str) -> str:
    """``template`` up to its ``{field}``, the rest of its fields filled from ``known``:
    the start every sentence made from it shares, whatever ``field`` holds."""
    return template.split("{" + field + "}")[0].format(**known)


def pairing_refusals(errors: Sequence[str], pairing: Mapping[str, Any]) -> List[str]:
    """The sentences of ``errors`` (a labelling's, :func:`resolve_joint_grid`) that refuse
    ``pairing`` itself: its tie refused (:data:`PAIRING_REFUSED`), neither of its images
    labelled (:data:`NEITHER_LABELLED`), or one of them placed and labelled by it too
    (:data:`PLACED_AND_TIED`). The same pairing saved earlier gives the same sentences, so
    these are its own whatever the saved inputs held."""
    a, b = (_image_name(k) for k in pairing_images(pairing))
    tied = _lead(PAIRING_REFUSED, "why", first=a, second=b)
    own = {
        NEITHER_LABELLED.format(first=a, second=b),
        PLACED_AND_TIED.format(image=a, partner=b),
        PLACED_AND_TIED.format(image=b, partner=a),
    }
    return [e for e in errors if e.startswith(tied) or e in own]


def placement_refusals(
    errors: Sequence[str], placement: Mapping[str, Any]
) -> List[str]:
    """The sentences of ``errors`` (a labelling's, :func:`resolve_joint_grid`) that refuse
    ``placement`` itself: refused (:data:`PLACEMENT_REFUSED`), an image the fiducials label
    (:data:`PLACED_LABELLED`), the datum with clicks (:data:`PLACED_DATUM_WITH_CLICKS`), an
    image a pairing also labels (:data:`PLACED_AND_TIED`) or no frame to count from
    (:data:`PLACEMENT_WITHOUT_FRAME`). The same placement saved earlier gives the same
    sentences, so these are its own whatever the saved inputs held."""
    image = _image_name(placement_image(placement))
    leads = (
        _lead(PLACEMENT_REFUSED, "why", image=image),
        _lead(PLACED_AND_TIED, "partner", image=image),
    )
    own = {
        template.format(image=image)
        for template in (
            PLACED_LABELLED,
            PLACED_DATUM_WITH_CLICKS,
            PLACEMENT_WITHOUT_FRAME,
        )
    }
    return [e for e in errors if e.startswith(leads) or e in own]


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
    detection was not made from these clicks, or when the detector's quality check
    dropped a clicked dot (``click_records.CLICKED_DOT_DROPPED``).

    Labels alone cannot tell: every detection from clicks counts from its clicked origin,
    so three clicks of the same shape on other dots carry the same labels. Each click's
    pixel must also snap to the dot the detection's own click labelled."""
    fresh = CR.clicked_record(CR.request_from_record(record, board), det)
    refusal = CR.relabel_refusal(record, fresh, det.board_type)
    if refusal is None:
        refusal = CR.dropped_click_refusal(det, fresh)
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
    *,
    placements: Sequence[Mapping[str, Any]],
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
    placements : ``[{camera, frame, clicks, index}]``, frames 1-based, each image at most
        once: an image placed by its click record (origin, +X and +Y as the world means
        them) and ``index``, its clicked origin dot's column and row counted from the world
        origin dot along +X and +Y.

    The labels are the board's own on a drawing with fiducials (and a ChArUco board's
    corner ids), and the datum's, counted from its clicked origin, on a custom dot board.
    Every image the board labels is labelled with no clicks. Each placed image is
    relabelled so its clicked origin dot carries its index under the world frame
    (:func:`click_records.place_image`) once that frame can be read: from the datum's
    clicks once the datum is labelled, else from the board's drawing, which is the same
    whatever image it is read on. Each pairing ties an image to a labelled one
    (:func:`click_records.tie_pair`), in dependency order, so a tied or placed image can
    label the next; one whose images are both labelled checks they agree. An image is
    tied by its first pairing; its clicks in a later one are read on its labels by their
    pixels. A preset datum labelled by its clicks is tied like any other image, and its
    clicks are carried onto the board's labels with it, so the frame they set stays on the
    dots they were clicked on. The frame is ``world_frame.resolve_frame`` on the datum:
    its clicks, else the drawing's frame (a preset) or the image frame (ChArUco), with the
    typed ``origin_mm``. Every labelled image is then placed by
    ``world_frame.frame_grid_index``.

    Never raises for a refusal: each is a sentence in ``errors`` (and the image's row
    ``reason``), and the images it leaves unlabelled are left out. A pairing with a
    skipped image ties nothing, and a placement of one places nothing. A placement is
    refused on a ChArUco board, on an image the fiducials label, on a datum with clicks
    (they set the frame its index counts from), when its clicks are not the ones its image
    was detected from, and when no frame is set; a pairing that would label a placed image
    (its partner labelled without it) is refused. A datum with clicks whose detection was
    refused names that detection's reason (:data:`DATUM_FRAME_REFUSED`); a datum in which
    no board was found asks for another Datum view (:data:`DATUM_NOT_DETECTED`), and one
    still unlabelled to be paired (:data:`DATUM_UNLABELLED`). An image left unlabelled with no refusal
    (not paired, not placed, not detected) is left out with its reason, not an error.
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
    elif datum_clicks is not None and datum_det.status != OK:
        # Its clicks could not label it (the detection from them was refused), or no board
        # was found in it: that reason is why the frame cannot be set.
        frame_blocked = True
        errors.append(
            DATUM_FRAME_REFUSED.format(
                camera=datum[0], frame=datum[1], why=datum_det.reason
            )
        )
    elif datum_clicks is not None:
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

    # Placements: each image labelled by its own clicks, placed by its index once the
    # world frame can be read.
    placed_at: Dict[ImageKey, Mapping[str, Any]] = {}
    if charuco and placements:
        errors.append(CR.CHARUCO_NOT_PLACED)
    for p in [] if charuco else placements:
        k = placement_image(p)
        if k not in current:
            errors.append(
                NO_SUCH_IMAGE.format(what="a placement", image=_image_name(k))
            )
        elif k in skip:
            continue
        elif labelled.get(k) == LABELLED_BY_FIDUCIALS:
            errors.append(PLACED_LABELLED.format(image=_image_name(k)))
        elif k == datum and datum_clicks is not None:
            errors.append(PLACED_DATUM_WITH_CLICKS.format(image=_image_name(k)))
        else:
            placed_at[k] = p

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
    # A placed image is labelled by its placement: a pairing whose other image is labelled
    # without it (by the board, the datum's clicks, a placement or other pairings) would
    # label it a second time, and is refused.
    all_keys = [pairing_images(p) for p in ([] if charuco else pairings)]
    roots = set(labelled) | set(placed_at)
    double = set()
    for i in live:
        a, b = all_keys[i]
        for k, other in ((a, b), (b, a)):
            if k in placed_at and other in _tied_from(
                roots - {k}, all_keys, [j for j in live if j != i]
            ):
                errors.append(
                    PLACED_AND_TIED.format(
                        image=_image_name(k), partner=_image_name(other)
                    )
                )
                double.add(i)
                break
    live = [i for i in live if i not in double]
    first_pairing: Dict[ImageKey, int] = {}
    for i in live:
        for k in pairing_images(pairings[i]):
            first_pairing.setdefault(k, i)
    if datum_record is not None:
        first_pairing.pop(datum, None)  # the datum was detected from its own clicks
    for k in placed_at:
        first_pairing.pop(k, None)  # detected from its placement's clicks

    def placing_frame() -> Optional[WorldFrame]:
        """The world frame a placement's index counts from, None until it can be read:
        the datum's clicks once the datum is labelled, else the board's own frame (the
        drawing's, offset by the typed origin), which is the same whatever image it is
        read on. A frame that cannot be resolved is None here; the world frame below
        names its refusal."""
        if frame_blocked:
            return None
        if datum_record is not None:
            reader = current[datum] if datum in labelled else None
        elif current[datum].status == OK:
            reader = current[datum]
        else:
            reader = next((current[k] for k in sorted(labelled)), None)
        if reader is None:
            return None
        try:
            return (
                resolve_frame(reader, board_params, datum_record)
                if datum_record is not None
                else resolve_frame(reader, board_params, None, origin_mm)
            )
        except (FrameError, FrameInputError):
            return None

    def place(k: ImageKey, on: WorldFrame) -> None:
        """Place image ``k`` by its index under the world frame ``on``, or record why not."""
        p = placed_at[k]
        try:
            record = _labelling_record(current[k], p["clicks"], board)
            tie = CR.place_image(
                CR.PairImage(_image_name(k), current[k], record),
                on.rotation,
                on.origin_board_mm,
                p["index"],
                board_params,
            )
        except (CR.TieRefused, CR.ClicksRefused, ClickOffDot) as exc:
            errors.append(PLACEMENT_REFUSED.format(image=_image_name(k), why=exc))
            reason[k] = str(exc)
            return
        current[k] = tie.image.detection
        labelled[k] = LABELLED_BY_PLACED

    pending = list(live)
    to_place = sorted(placed_at)
    while pending or to_place:
        progressed = False
        on = placing_frame() if to_place else None
        if on is not None:
            for k in to_place:
                place(k, on)
            to_place = []
            progressed = True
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
                # Both labelled (a loop closing, or the datum labelled by its own
                # clicks): the pairing only checks that their labels agree.
                tie = CR.tie_pair(
                    CR.PairImage(_image_name(lk), current[lk], l_rec),
                    CR.PairImage(_image_name(ok_), o_det, o_rec),
                    board_params,
                    agree=ok_ in labelled,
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
    for k in to_place:
        errors.append(PLACEMENT_WITHOUT_FRAME.format(image=_image_name(k)))
        reason[k] = PLACEMENT_WITHOUT_FRAME.format(image=_image_name(k))

    # The world frame, from the datum.
    frame: Optional[WorldFrame] = None
    if not frame_blocked:
        if datum not in labelled and current[datum].status not in (OK, NEEDS_CLICKS):
            errors.append(
                DATUM_NOT_DETECTED.format(
                    camera=datum[0], frame=datum[1], why=current[datum].reason
                )
            )
        elif datum not in labelled and not datums_labels:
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
    detect_clicked: Callable[[int, int, Mapping[str, Any]], DetectionResult],
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    *,
    placements: Sequence[Mapping[str, Any]],
) -> Dict[int, List[DetectionResult]]:
    """``detections_by_cam`` with each image that needs clicks detected from the clicks
    that label it, for :func:`resolve_joint_grid`.

    The rig's lowest camera's image at ``datum_frame`` is detected from ``datum_clicks``;
    every other image that needs clicks from its placement's clicks (``placements``,
    ``[{camera, frame, clicks, index}]``), else from its first pairing's clicks on it, a
    pairing with a skipped image (``[camera, frame]``) not counted, as it ties nothing
    (``click_records.labelled_from_record``, ``detect_clicked(camera, frame, request)``
    detecting image ``(camera, frame)``, frame 1-based, from a click request); a click that
    now lands on another dot refuses the image, naming the click. These are the clicks
    ``resolve_joint_grid`` reads the image's labels from. A datum the board labels keeps
    its labels, and its clicks must still snap to the dots they were saved on
    (``click_records.check_labelled_record``). A skipped image is not detected from a
    placement. Every other image is returned as it is, and only the images that need
    clicks are detected.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    skip = {(int(c), int(f)) for c, f in skipped}
    records: Dict[int, Dict[int, Mapping[str, Any]]] = {}

    def needs_clicks(key: ImageKey) -> bool:
        det = _image_detection(detections_by_cam, key)
        return key not in skip and det is not None and det.status == NEEDS_CLICKS

    if datum_clicks is not None:
        records[cams[0]] = {int(datum_frame): datum_clicks}
    for p in placements:
        key = placement_image(p)
        if needs_clicks(key):
            records.setdefault(key[0], {}).setdefault(key[1], p["clicks"])
    for p in pairings:
        if any(k in skip for k in pairing_images(p)):
            continue
        for side in ("a", "b"):
            key = (int(p[side]["camera"]), int(p[side]["frame"]))
            if needs_clicks(key):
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
        out[cam] = [
            CR.labelled_from_record(
                det,
                recs[f],
                lambda request, cam=cam, f=f: detect_clicked(cam, f, request),
                board_params.board,
            )
            if f in recs
            else det
            for det, f in zip(dets, frames, strict=True)
        ]
    return out
