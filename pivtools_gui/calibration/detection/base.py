"""calibration.detection.base — the unified detection result + detector protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol

import numpy as np

from .dots import NEEDS_CLICKS, OK, REFUSED

STATUSES = (OK, REFUSED, NEEDS_CLICKS)
"""What a detection can come to: a usable board (``ok``), a view the detector
refuses (``refused``, its reason says why), or a dot board that cannot be labelled
until the user clicks its origin, +x and +y (``needs_clicks``)."""


@dataclass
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
    level_data : stepped-board solve input, or None for single-grid boards. The two
        physical planes of a stepped target, ``{'a': {...}, 'b': {...}}`` (either may
        be None when only one level was found), each a raw per-level grid dict with
        ``centers`` (M,2), ``grid_indices`` (M,2), ``H`` (3,3 grid->pixel homography),
        ``vec1``/``vec2`` (the BFS basis vectors) and scalar counts. The stepped
        calibrator anchors the datum world frame and re-stitches non-datum poses from
        these per-level homographies and bases — they are a first-class fit input, NOT
        diagnostics, so they are persisted to the sidecar like ``board_to_pixel``.
    diagnostics : free-form detector diagnostics. Debug metadata only — never a solve
        input; stripped before storage and before reaching the frontend.
    status : one of :data:`STATUSES`. A detector with no needs-clicks outcome (ChArUco)
        passes only ``success``, and the status follows from it.
    reason : "" when ok, else one plain sentence saying why (for ``needs_clicks``, also
        what to click).
    lattice : (N,) "A" or "B", the drawing lattice of each dot (dot boards; all "A" on
        a flat board), or None.
    level : (N,) int, 0 for the level nearest the camera and 1 for the far level (dot
        boards; all 0 on a flat board), or None.
    anchored : True when ``grid_indices`` are drawing indices fixed by the board's
        fiducials or the user's clicks (dot boards; always True when ok), None for a
        detector that does not report it.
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
    level_data: Optional[Dict[str, Any]] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    status: Optional[str] = None
    reason: str = ""
    lattice: Optional[np.ndarray] = None
    level: Optional[np.ndarray] = None
    anchored: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.status is None:
            self.status = OK if self.success else REFUSED
        if self.status not in STATUSES:
            raise ValueError(
                f"detection status must be one of {STATUSES}, got {self.status!r}"
            )
        if bool(self.success) != (self.status == OK):
            raise ValueError(
                f"detection status {self.status!r} contradicts success={self.success}"
            )
        self.image_points = np.asarray(self.image_points, dtype=np.float64).reshape(
            -1, 2
        )
        self.board_local_points = np.asarray(
            self.board_local_points, dtype=np.float64
        ).reshape(-1, 3)
        if self.grid_indices is not None:
            self.grid_indices = np.asarray(self.grid_indices).reshape(-1, 2)
        if self.point_ids is not None:
            self.point_ids = np.asarray(self.point_ids).reshape(-1)
        if self.synthetic_mask is not None:
            self.synthetic_mask = np.asarray(self.synthetic_mask, dtype=bool).reshape(
                -1
            )
        if self.lattice is not None:
            self.lattice = np.asarray(self.lattice, dtype="<U1").reshape(-1)
        if self.level is not None:
            self.level = np.asarray(self.level, dtype=np.int64).reshape(-1)

    @property
    def n(self) -> int:
        return int(self.image_points.shape[0])


class BoardDetector(Protocol):
    """Detect a calibration board in one image."""

    board_type: str

    def detect(self, image: np.ndarray) -> DetectionResult: ...
