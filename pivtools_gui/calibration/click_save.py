"""calibration.click_save — the one write a click save makes into ``inputs.mat``.

The flat click route (``/calibration/clicks/save``) and the stepped one
(``/calibration/stepped/inputs/save``) label views from the user's clicks, each in its
own way, and then store the same thing: each view's click record (or its removal), the
typed origin_mm, and the new detection of each view the save detected again. That
write, and the checks made inside the sidecar's lock before it, live here once:

- the clicks were made on the detection set the sidecar holds now (its
  ``detection_stamp``), else nothing is written (:func:`stamp_refusal`);
- a typed origin_mm is never stored beside camera 1's datum click record
  (``click_records.stored_origin_mm``).

Every failure is answered with one sentence naming its cause (:class:`ClickSave`): an
``inputs.mat`` made by an older PIVTOOLs or damaged (detect again, so ``stale``), one
made by a newer PIVTOOLs, one the disk would not give up, or one it would not write.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .click_records import ClicksRefused, stored_origin_mm
from .detection.base import DetectionResult
from .inputs_store import (
    InputsCorrupt,
    InputsReadError,
    InputsRecord,
    NewerInputsError,
    try_load_inputs,
    update_inputs,
)
from .record import OutdatedRecordError

# The stored detections are a set the clicks were not made on.
DETECTIONS_CHANGED = (
    "the detections changed since these clicks were made (they were detected again) "
    "-- reload the detections and click again"
)
# A hand-edited sidecar: its detections carry no stamp to check the clicks against.
DETECTIONS_UNSTAMPED = (
    "the saved detections carry no detection stamp -- detect the views again"
)


@dataclass(frozen=True)
class ClickSave:
    """What a click save came to: the record as written, or why nothing was written.

    ``stale`` marks a refusal whose remedy is a detection: the clicks were made on
    another detection set, or the sidecar was made by an older PIVTOOLs or is damaged.
    ``n_fit_views`` is, per camera (``"<camera>"``) whose views are stored, how many of
    them a generate from the written record fits: the count the few-view k2 rule reads.
    """

    written: Optional[InputsRecord]
    error: Optional[str] = None
    stale: bool = False
    n_fit_views: Dict[str, int] = field(default_factory=dict)


def stored_detection_stamp(side: Optional[InputsRecord]) -> Optional[str]:
    """The stamp a click request echoes for ``side``: its ``detection_stamp``, or None
    when it holds no detections (none written yet, or no sidecar)."""
    if side is None or not side.detections:
        return None
    return side.detection_stamp


def stamp_refusal(side: Optional[InputsRecord], request_stamp: Any) -> Optional[str]:
    """Why clicks made on the detection set ``request_stamp`` names cannot be saved over
    ``side``, or None when they can: the request must echo
    :func:`stored_detection_stamp`."""
    if side is not None and side.detections and not side.detection_stamp:
        return DETECTIONS_UNSTAMPED
    if request_stamp != stored_detection_stamp(side):
        return DETECTIONS_CHANGED
    return None


def _refusal(exc: Exception) -> ClickSave:
    """The answer for a sidecar that cannot be read or written, worded by its cause."""
    if isinstance(exc, (OutdatedRecordError, InputsCorrupt)):
        return ClickSave(None, str(exc), stale=True)
    if isinstance(exc, NewerInputsError):
        return ClickSave(None, str(exc))
    if isinstance(exc, InputsReadError):
        return ClickSave(None, f"clicks not saved: {exc}")
    return ClickSave(None, f"clicks not saved: inputs.mat could not be written ({exc})")


def load_for_clicks(
    model_dir: Path,
) -> Tuple[Optional[InputsRecord], Optional[ClickSave]]:
    """``(sidecar, None)`` for a click route to read its stored detections from, or
    ``(None, refusal)`` when the sidecar cannot be read (:class:`ClickSave`)."""
    try:
        return try_load_inputs(model_dir), None
    except (OutdatedRecordError, InputsCorrupt, NewerInputsError, OSError) as exc:
        return None, _refusal(exc)


def _with_new_detections(
    detections: Dict[int, List[DetectionResult]],
    frames: Sequence[int],
    redetected: Mapping[int, Mapping[int, DetectionResult]],
) -> Dict[int, List[DetectionResult]]:
    """``detections`` with each stored view whose frame was detected again replaced.

    ``detections[camera][n]`` is the view of frame ``frames[n]``.
    """
    return {
        camera: [
            redetected.get(camera, {}).get(frame, det)
            for frame, det in zip(frames, views, strict=False)
        ]
        + views[len(frames) :]
        for camera, views in detections.items()
    }


def save_clicks(
    model_dir: Path,
    *,
    request_stamp: Any,
    records: Mapping[int, Mapping[int, Optional[dict]]],
    typed_origin: Tuple[bool, Optional[list]],
    datum: Tuple[int, int],
    kind: Tuple[str, str],
    frames: Sequence[int],
    redetected: Mapping[int, Mapping[int, DetectionResult]],
    count_fit: Callable[[int, Sequence[DetectionResult], Mapping[int, dict]], int],
) -> ClickSave:
    """Store a click save's records in ``model_dir``'s ``inputs.mat``, under its lock.

    ``records`` maps camera and frame to the view's new click record, or None to remove
    it. ``typed_origin`` is ``(given, value)``: the request's typed origin_mm when it
    names one. ``datum`` is ``(camera 1, datum frame)``, whose record names the origin
    itself. ``kind`` is ``(path_type, board_type)``, written when no sidecar exists yet.
    ``redetected`` maps camera and frame to a view's new detection, which replaces the
    stored one (``frames[n]`` is the frame of stored view ``n``); a new detection is a
    new detection set, whose stamp the written record carries. ``count_fit(camera,
    detections, records)`` counts the views of one camera's stored detections that its
    path's generate fits, given the camera's stored click records by frame; the answer
    carries it per camera (``ClickSave.n_fit_views``).

    Nothing is written, and the answer says why, when the clicks were made on another
    detection set (:func:`stamp_refusal`), when a typed origin_mm would sit beside the
    datum's click record, or when the sidecar cannot be read or written.
    """
    refused: List[str] = []

    def _mutate(prev: Optional[InputsRecord]) -> Optional[Dict[str, Any]]:
        why = stamp_refusal(prev, request_stamp)
        if why is not None:
            refused.append(why)
            return None
        clicks = {c: dict(v) for c, v in (prev.clicks if prev else {}).items()}
        for camera, by_frame in records.items():
            for frame, record in by_frame.items():
                if record is None:
                    clicks.get(camera, {}).pop(frame, None)
                else:
                    clicks.setdefault(camera, {})[frame] = record
        given, typed = typed_origin
        fields: Dict[str, Any] = {
            "path_type": prev.path_type if prev else kind[0],
            "board_type": prev.board_type if prev else kind[1],
            "clicks": {c: v for c, v in clicks.items() if v},
            "origin_mm": stored_origin_mm(
                given,
                typed,
                prev.origin_mm if prev else None,
                clicks.get(datum[0], {}).get(datum[1]),
            ),
        }
        if prev is not None and prev.detections and redetected:
            fields["detections"] = _with_new_detections(
                prev.detections, frames, redetected
            )
        return fields

    try:
        written = update_inputs(model_dir, _mutate)
    except ClicksRefused as exc:
        return ClickSave(None, str(exc))
    except (OutdatedRecordError, InputsCorrupt, NewerInputsError, OSError) as exc:
        return _refusal(exc)
    if written is None:
        return ClickSave(None, refused[0], stale=True)
    stored = {} if written.detections is None else written.detections
    return ClickSave(
        written,
        n_fit_views={
            str(camera): count_fit(camera, dets, written.clicks.get(camera, {}))
            for camera, dets in sorted(stored.items())
        },
    )
