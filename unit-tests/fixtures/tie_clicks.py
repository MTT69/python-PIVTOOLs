"""Scripted ties between multi-camera images, as a user makes them in the GUI.

An image the detector cannot label by itself (its fiducials out of view, or a board without
any) is tied to an image that is labelled: the same three dots (origin, +X, +Y) clicked in
both. Each side of a tie is stored as the click record the pairing route stores:

- an image the detector labelled: its clicks snapped to its labels;
- an image that needs clicks, on its first tie: detected from those clicks, and its record the
  labelled record of the clicks;
- the same image in a later tie: its clicks snapped onto that detection.

Where the pixels come from and which dots two images share are the caller's: the truth of a
rendered rig (``fixtures.rig_render.rig_ties``), or DaVis's marks on a real run.
"""

from __future__ import annotations

import dataclasses
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.world_frame import label_clicks

ImageKey = Tuple[int, int]  # (camera, 1-based frame)
Dots = Sequence[Any]  # three dots: origin, +X, +Y


@dataclasses.dataclass
class TieScript:
    """The ties a user clicks.

    ``px_of(image, dot)`` is the pixel of a dot in an image. ``shared(image, partner)`` is the
    dots clicked, ``(dots in the image, dots in the partner)``, or None when the two images
    share no three dots. ``load(camera, frame)`` gives an image's pixels. ``records`` holds
    each needs-clicks image's detection from its first clicks.
    """

    detections: Dict[int, List[DetectionResult]]
    board: dict
    load: Callable[[int, int], np.ndarray]
    px_of: Callable[[ImageKey, Any], Sequence[float]]
    shared: Callable[[ImageKey, ImageKey], Optional[Tuple[Dots, Dots]]]
    records: Dict[ImageKey, DetectionResult] = dataclasses.field(default_factory=dict)

    def _status(self, key: ImageKey) -> str:
        return self.detections[key[0]][key[1] - 1].status

    def request(self, key: ImageKey, dots: Dots) -> dict:
        """The click request on three dots of an image, as the GUI sends it."""
        req = {
            role: {"px": [float(v) for v in self.px_of(key, dot)]}
            for role, dot in zip(CR.CLICK_ROLES, dots, strict=True)
        }
        req["origin_mm"] = None
        return req

    def side(self, key: ImageKey, dots: Dots) -> dict:
        """One side of a tie, ``{camera, frame, clicks}``, with its stored click record."""
        req = self.request(key, dots)
        px = {role: req[role]["px"] for role in CR.CLICK_ROLES}
        status = self._status(key)
        if status == OK:
            rec = label_clicks(self.detections[key[0]][key[1] - 1], px)
        elif status == NEEDS_CLICKS and key not in self.records:
            clicked = CR.detect_clicked(self.load(*key), self.board, req)
            rec = CR.clicked_record(req, clicked)
            self.records[key] = clicked
        elif status == NEEDS_CLICKS:
            rec = label_clicks(self.records[key], px)
        else:
            raise AssertionError(f"camera {key[0]} image {key[1]} is {status}")
        return {"camera": key[0], "frame": key[1], "clicks": rec}

    def datum_clicks(self, datum: ImageKey, dots: Dots) -> dict:
        """The datum's click record (origin, +X, +Y), labelling it when it needs clicks."""
        return self.side(datum, dots)["clicks"]

    def tie(self, image: ImageKey, partner: ImageKey) -> dict:
        """The pairing tying ``image`` to ``partner`` on the dots they share."""
        dots = self.shared(image, partner)
        assert dots is not None, f"{image} and {partner} share no three dots"
        return {"a": self.side(partner, dots[1]), "b": self.side(image, dots[0])}

    def tie_all(
        self,
        labelled: Iterable[ImageKey] = (),
        partners: Optional[Mapping[ImageKey, ImageKey]] = None,
    ) -> List[dict]:
        """Tie every image that needs clicks, in passes until none is left; returns the
        pairings in the order saved.

        Labelled at the start: every image the detector labelled, and ``labelled`` (a datum
        labelled by its clicks). Each pass takes the untied images in (camera, frame) order and
        ties each to ``partners[image]`` when that is labelled by then, else (when the image has
        no entry there) to the first labelled image sharing three dots: those at its position
        first, then the rest, each in (camera, frame) order. A tied image is labelled for the
        rest of the pass. A pass that ties nothing while images are left raises.
        """
        partners = dict(partners or {})
        keys = [
            (c, f + 1)
            for c in sorted(self.detections)
            for f in range(len(self.detections[c]))
        ]
        done = {k for k in keys if self._status(k) == OK} | set(labelled)
        todo = [k for k in keys if self._status(k) == NEEDS_CLICKS and k not in done]
        pairings: List[dict] = []
        while todo:
            left = []
            for image in todo:
                partner = self._partner(image, done, partners)
                if partner is None:
                    left.append(image)
                    continue
                pairings.append(self.tie(image, partner))
                done.add(image)
            assert len(left) < len(todo), (
                f"no labelled image shares three dots with {left}"
            )
            todo = left
        return pairings

    def _partner(
        self, image: ImageKey, done: set, partners: Mapping[ImageKey, ImageKey]
    ) -> Optional[ImageKey]:
        if image in partners:
            return partners[image] if partners[image] in done else None
        order = sorted(done, key=lambda k: (k[1] != image[1], k))
        return next((p for p in order if self.shared(image, p) is not None), None)
