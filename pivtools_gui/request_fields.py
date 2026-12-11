"""Request fields the backend reads, and the refusal of one it cannot read.

The refusal is kept apart from the routes that raise it so the app's error handlers
(:mod:`pivtools_gui.errors`) can answer it as bad input without importing a blueprint.
The query-field parsers beside it read each field explicitly and refuse it by name,
never as its default: Werkzeug's ``args.get(name, type=...)`` returns the default when
the value does not convert, so a garbled frame would be read as frame 1.
"""

from __future__ import annotations

import math
from typing import AbstractSet, Optional, Tuple

from pivtools_gui.utils import camera_number


class RequestFieldRefused(ValueError):
    """A request field of the wrong type or out of its range, named in the sentence: a
    caller error answered by name (400, or the route's own refusal), never a 500. Never
    read as something else (``"false"`` as true, ``2.5`` as 2, ``true`` as 1)."""


# Spellings of a query flag. Anything else is refused, never read as false.
FLAG_TRUE = ("1", "true", "True", "TRUE")
FLAG_FALSE = ("0", "false", "False", "FALSE")


def refuse_unread_query_fields(req, route: str, read: AbstractSet[str]) -> None:
    """Refuse a query that sends a field ``route`` does not read.

    A field the route does not read would otherwise be dropped in silence: a misspelt
    name (``basepath_idx`` for ``base_path_idx``) leaves the route on the field's default
    with nothing to say why.

    Raises:
        RequestFieldRefused: The query holds a field outside ``read``; the message names
            each such field, the route, and the fields it reads.
    """
    unread = sorted(set(req.args.keys()) - set(read))
    if unread:
        raise RequestFieldRefused(
            f"{route} does not read the query field(s) "
            f"{', '.join(repr(name) for name in unread)}; it reads "
            f"{', '.join(repr(name) for name in sorted(read))}"
        )


def refuse_repeated_query_fields(req, route: str) -> None:
    """Refuse a query that sends a field more than once.

    Werkzeug's ``args.get(name)`` reads a repeated field at its first value, so
    ``?camera=1&camera=2`` would show camera 1 with nothing to say the 2 was dropped.

    Raises:
        RequestFieldRefused: A field is sent more than once; the message names each
            such field with every value it was sent, and the route.
    """
    repeated = sorted(
        (name, values) for name, values in req.args.lists() if len(values) > 1
    )
    if repeated:
        listed = "; ".join(
            f"{name!r} as {', '.join(repr(v) for v in values)}"
            for name, values in repeated
        )
        raise RequestFieldRefused(
            f"{route} reads each query field once; the query sends {listed}"
        )


def query_whole_number(
    req, name: str, default: Optional[int], minimum: Optional[int] = None
) -> Optional[int]:
    """Query field ``name`` as a whole number, or ``default`` when the request has none.

    Raises:
        RequestFieldRefused: The value is not a whole number, or is below ``minimum``;
            the message names the field and quotes the value.
    """
    raw = req.args.get(name)
    if raw is None:
        return default
    floor = "" if minimum is None else f" from {minimum}"
    refused = RequestFieldRefused(
        f"'{name}' must be a whole number{floor} (got {raw!r})"
    )
    try:
        value = int(raw)
    except ValueError:
        raise refused from None
    if minimum is not None and value < minimum:
        raise refused
    return value


def query_finite_number(
    req, name: str, default: Optional[float], positive: bool = False
) -> Optional[float]:
    """Query field ``name`` as a finite number (above 0 when ``positive``), or
    ``default`` when the request has none.

    Raises:
        RequestFieldRefused: The value is not a finite number, or not above 0 when it
            must be; the message names the field and quotes the value.
    """
    raw = req.args.get(name)
    if raw is None:
        return default
    kind = "a finite number above 0" if positive else "a finite number"
    refused = RequestFieldRefused(f"'{name}' must be {kind} (got {raw!r})")
    try:
        value = float(raw)
    except ValueError:
        raise refused from None
    if not math.isfinite(value) or (positive and value <= 0):
        raise refused
    return value


def query_flag(req, name: str) -> bool:
    """Query flag ``name``: one of :data:`FLAG_TRUE` or :data:`FLAG_FALSE`, false when
    the request has none.

    Raises:
        RequestFieldRefused: Any other spelling; the message names the field and
            quotes the value.
    """
    raw = req.args.get(name)
    if raw is None or raw in FLAG_FALSE:
        return False
    if raw in FLAG_TRUE:
        return True
    raise RequestFieldRefused(f"'{name}' must be 1 or 0, true or false (got {raw!r})")


def query_camera(req) -> int:
    """Query field ``camera`` as a camera number (``2`` or ``Cam2``), 1 when absent.

    Raises:
        RequestFieldRefused: It names no camera; the message quotes the value.
    """
    raw = req.args.get("camera", default="1")
    try:
        return camera_number(raw)
    except ValueError:
        raise RequestFieldRefused(
            f"'camera' must be a camera number (got {raw!r})"
        ) from None


def query_camera_pair(req, name: str) -> Tuple[int, int]:
    """Required query field ``name`` as a camera pair sent as ``"cam1,cam2"``.

    Raises:
        RequestFieldRefused: It is absent, or not two whole numbers; the message names
            the field and quotes the value.
    """
    raw = req.args.get(name)
    try:
        first, second = (int(p) for p in (raw or "").split(","))
    except ValueError:
        raise RequestFieldRefused(
            f"'{name}' must be two camera numbers 'cam1,cam2' (got {raw!r})"
        ) from None
    return first, second


def query_choice(req, name: str, choices: Tuple[str, ...]) -> str:
    """Query field ``name`` as one of ``choices``; the first when the request has none.

    Raises:
        RequestFieldRefused: Any other value; the message names the field, quotes the
            value and lists the choices.
    """
    raw = req.args.get(name)
    if raw is None:
        return choices[0]
    if raw not in choices:
        raise RequestFieldRefused(f"'{name}' must be one of {choices} (got {raw!r})")
    return raw
