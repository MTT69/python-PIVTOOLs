"""calibration.detection.base — the unified detection result + detector protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np

from .dots import NEEDS_CLICKS, OK, REFUSED, Fiducial

STATUSES = (OK, REFUSED, NEEDS_CLICKS)
"""What a detection can come to: a usable board (``ok``), a view the detector
refuses (``refused``, its reason says why), or a dot board that cannot be labelled
until the user clicks its origin, +x and +y (``needs_clicks``)."""


@dataclass(frozen=True)
class DetectionResult:
    """What a board detector returns. One shape for every board type.

    Coordinate contract: ``image_points`` are image-down pixels (0-based, y-down);
    ``board_local_points`` are millimetres in the board's own canonical frame
    (col*spacing, row*spacing, 0) — NOT yet in the user world frame. The world
    frame is applied later by ``world_frame``.

    Attributes
    ----------
    success : whether a usable board was found (``status == "ok"``)
    board_type : 'dotboard' | 'stepped' | 'charuco'
    image_points : (N,2) image-down pixels
    board_local_points : (N,3) mm, board canonical frame
    grid_indices : (N,2) integer (col, row) for every detected feature. Dot boards: the
        board-drawing index (i, j) of each dot within its lattice (``lattice``), the same
        on every view and camera. ChArUco: derived from the corner id. This is what the
        world-frame resolver operates on.
    point_ids : (N,) global feature ids (charuco corner ids) or None (dotboard).
        Globally consistent across cameras/views — used for stereo correspondence.
    board_to_pixel : (3,3) homography board-grid -> pixel, or None.
    spacing_mm : nominal feature spacing in mm.
    synthetic_mask : (N,) bool or None. True where the point was NOT measured
        directly from a blob centroid but synthesised by the detector (template-
        matching rescue of a missed dot, or model infill of a droplet-biased dot).
        Synthetic points still enter the fit unchanged — the mask exists so figures
        and diagnostics can show them honestly.
    diagnostics : free-form detector diagnostics. Debug metadata, never read by the
        calibration; stripped before storage and before reaching the frontend.
    status : one of :data:`STATUSES`. A detector with no needs-clicks outcome (ChArUco)
        passes only ``success``, and the status follows from it. The result is frozen,
        so the status and ``success`` agree for its whole life; build a changed result
        with ``dataclasses.replace``.
    reason : "" when ok, else one plain sentence saying why (for ``needs_clicks``, also
        what to click).
    lattice : (N,) "A" or "B", the drawing lattice of each dot (dot boards; all "A" on
        a flat board), or None.
    level : (N,) int, 0 for the level nearest the camera and 1 for the far level (dot
        boards; all 0 on a flat board), or None.
    anchored : True when ``grid_indices`` are drawing indices fixed by the board's
        fiducials or the user's clicks (dot boards; always True when ok), None for a
        detector that does not report it.
    anchored_by : what labelled the dots (dot boards): the fiducials' name, ``"clicks"``
        for the user's clicks alone, ``"clicks (agrees with <fiducials>)"``, or
        ``"tied"`` for a view labelled by its clicks and then relabelled onto another
        image's labels by clicks on the same three dots (``click_records.tie_pair``,
        which a stereo pair's ``tie_stereo_labels`` uses); None for a view no labels were
        fixed on, or a detector that does not report it.
    click_labels : the label of each clicked dot, in click order (origin, +X, +Y), read
        before any quality gate drops a dot: ``{"index": [i, j], "lattice", "level"}``,
        or None for a click off the drawing (dot boards detected on a drawing with an
        extent; the app's click detections, on ``click_records.clicked_board``, label
        every clicked dot, and a stored None is refused). None when the clicks did not
        label the view, or no clicks were given. The stored click record is built from it
        (``click_records.clicked_record``).
    fiducials : the board's fiducials that labelled the view, each where the detector
        found it in the image (:class:`~pivtools_gui.calibration.detection.dots.Fiducial`:
        its drawing form, x and y in the ``image_points`` pixel convention, and level).
        Empty when the fiducials did not label the view (clicks alone, or a view that is
        not ok), and always for a ChArUco board, which has none; never a place predicted
        from the dots.
    """

    success: bool
    board_type: str
    image_points: np.ndarray
    board_local_points: np.ndarray
    grid_indices: Optional[np.ndarray] = None
    point_ids: Optional[np.ndarray] = None
    board_to_pixel: Optional[np.ndarray] = None
    spacing_mm: Optional[float] = None
    synthetic_mask: Optional[np.ndarray] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    status: Optional[str] = None
    reason: str = ""
    lattice: Optional[np.ndarray] = None
    level: Optional[np.ndarray] = None
    anchored: Optional[bool] = None
    anchored_by: Optional[str] = None
    click_labels: Optional[List[Optional[Dict[str, Any]]]] = None
    fiducials: Tuple[Fiducial, ...] = ()

    def __post_init__(self) -> None:
        # Frozen: the status/success agreement checked here holds for the result's life.
        # The normalised fields are set once, through object.__setattr__.
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        if self.status is None:
            put("status", OK if self.success else REFUSED)
        if self.status not in STATUSES:
            raise ValueError(
                f"detection status must be one of {STATUSES}, got {self.status!r}"
            )
        if bool(self.success) != (self.status == OK):
            raise ValueError(
                f"detection status {self.status!r} contradicts success={self.success}"
            )
        put(
            "image_points",
            np.asarray(self.image_points, dtype=np.float64).reshape(-1, 2),
        )
        put(
            "board_local_points",
            np.asarray(self.board_local_points, dtype=np.float64).reshape(-1, 3),
        )
        if self.grid_indices is not None:
            put("grid_indices", np.asarray(self.grid_indices).reshape(-1, 2))
        if self.point_ids is not None:
            put("point_ids", np.asarray(self.point_ids).reshape(-1))
        if self.synthetic_mask is not None:
            put(
                "synthetic_mask",
                np.asarray(self.synthetic_mask, dtype=bool).reshape(-1),
            )
        if self.lattice is not None:
            put("lattice", np.asarray(self.lattice, dtype="<U1").reshape(-1))
        if self.level is not None:
            put("level", np.asarray(self.level, dtype=np.int64).reshape(-1))
        put("fiducials", tuple(self.fiducials))
        if not all(isinstance(f, Fiducial) for f in self.fiducials):
            raise ValueError(
                f"detection fiducials must be Fiducial records, got {self.fiducials!r}"
            )
        if self.fiducials and self.status != OK:
            raise ValueError(
                f"a {self.status!r} detection was labelled by no fiducial, so its "
                f"fiducials are empty, got {self.fiducials!r}"
            )

    @property
    def n(self) -> int:
        return int(self.image_points.shape[0])


# The detection ``board_type`` of a ChArUco board: its corners are labelled by marker ids,
# so it has no fiducials to show.
CHARUCO_BOARD_TYPE = "charuco"


def fiducial_json(f: Fiducial) -> Dict[str, Any]:
    """One found fiducial as the sidecar stores it and the routes send it:
    ``{kind, x, y, level}``, x and y in the ``image_points`` pixel convention."""
    return {"kind": f.kind, "x": float(f.x), "y": float(f.y), "level": int(f.level)}


def fiducials_json(det: DetectionResult) -> Optional[List[Dict[str, Any]]]:
    """A detection's fiducials as the routes send them: a list of :func:`fiducial_json`
    for a dot board (empty when no fiducial labelled the view), and None for a ChArUco
    board, which has no fiducials to read, so the overlay neither draws one nor says one
    was missed."""
    if det.board_type == CHARUCO_BOARD_TYPE:
        return None
    return [fiducial_json(f) for f in det.fiducials]


class BoardDetector(Protocol):
    """Detect a calibration board in one image.

    ``params`` is the board the detector looks for (``DotBoardParams`` or
    ``CharucoParams``); the world frame and the stored geometry are read from it.
    """

    board_type: str
    params: Any

    def detect(self, image: np.ndarray) -> DetectionResult: ...
