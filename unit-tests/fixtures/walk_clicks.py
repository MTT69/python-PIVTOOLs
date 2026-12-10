"""Scripted clicks along the multi-camera walk (``global_grid.joint_walk``), as a user makes
them in the GUI.

After each saved pairing the walk is read again and its next untied step is clicked: the
step's image and a partner, on three dots (origin, +X, +Y) in each. Each side is stored as
the click record the pairing route stores:

- an image the detector labelled: its clicks snapped to its labels;
- an image that needs clicks, on its first pairing: detected from those clicks, and its record
  the labelled record of the clicks;
- the same image in a later pairing: its clicks snapped onto that detection.

Where the pixels come from and which partner is clicked are the caller's: the truth of a
rendered rig (``fixtures.rig_render.rig_clicks``), or DaVis's marks on a real run.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.world_frame import label_clicks

ImageKey = Tuple[int, int]  # (camera, 1-based frame)


@dataclasses.dataclass
class ClickScript:
    """The walk's clicks.

    ``px_of(image, dot)`` is the pixel of a dot in an image; ``pick(step)`` is
    ``(partner, dots in the step's image, dots in the partner)``, each dots a sequence of
    three (origin, +X, +Y). ``load(camera, frame)`` gives an image's pixels. ``records`` holds
    each needs-clicks image's detection from its first clicks.
    """

    detections: Dict[int, List[DetectionResult]]
    board: dict
    load: Callable[[int, int], np.ndarray]
    px_of: Callable[[ImageKey, Any], Sequence[float]]
    pick: Callable[[GG.WalkStep], Tuple[ImageKey, Sequence, Sequence]]
    records: Dict[ImageKey, DetectionResult] = dataclasses.field(default_factory=dict)

    def request(self, key: ImageKey, dots: Sequence) -> dict:
        """The click request on three dots of an image, as the GUI sends it."""
        req = {
            role: {"px": [float(v) for v in self.px_of(key, dot)]}
            for role, dot in zip(CR.CLICK_ROLES, dots, strict=True)
        }
        req["origin_mm"] = None
        return req

    def side(self, key: ImageKey, dots: Sequence) -> dict:
        """One side of a pairing, ``{camera, frame, clicks}``, with its stored click record."""
        req = self.request(key, dots)
        px = {role: req[role]["px"] for role in CR.CLICK_ROLES}
        det = self.detections[key[0]][key[1] - 1]
        if det.status == OK:
            rec = label_clicks(det, px)
        elif det.status == NEEDS_CLICKS and key not in self.records:
            clicked = CR.detect_clicked(self.load(*key), self.board, req)
            rec = CR.clicked_record(req, clicked)
            self.records[key] = clicked
        elif det.status == NEEDS_CLICKS:
            rec = label_clicks(self.records[key], px)
        else:
            raise AssertionError(f"camera {key[0]} image {key[1]} is {det.status}")
        return {"camera": key[0], "frame": key[1], "clicks": rec}

    def datum_clicks(self, datum: ImageKey, dots: Sequence) -> dict:
        """The datum's click record (origin, +X, +Y), labelling it when it needs clicks."""
        return self.side(datum, dots)["clicks"]

    def walk(self, params, datum_frame: int) -> Tuple[List[dict], List[GG.WalkStep]]:
        """Follow the walk to its end. Returns the pairings in the order saved and the walk
        as it stands after the last one."""
        pairings: List[dict] = []
        tied: set = set()
        while True:
            steps = GG.joint_walk(self.detections, params, datum_frame, pairings, [])
            todo = [s for s in steps if s.partner is not None and s.image not in tied]
            if not todo:
                return pairings, steps
            step = todo[0]
            partner, img_dots, partner_dots = self.pick(step)
            pairings.append(
                {
                    "a": self.side(partner, partner_dots),
                    "b": self.side(step.image, img_dots),
                }
            )
            tied.add(step.image)
