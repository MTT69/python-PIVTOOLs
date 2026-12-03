"""The refusal of a request field the backend cannot read.

Kept apart from the routes that raise it so the app's error handlers
(:mod:`pivtools_gui.errors`) can answer it as bad input without importing a blueprint.
"""

from __future__ import annotations


class RequestFieldRefused(ValueError):
    """A request field of the wrong type or out of its range, named in the sentence: a
    caller error answered by name (400, or the route's own refusal), never a 500. Never
    read as something else (``"false"`` as true, ``2.5`` as 2, ``true`` as 1)."""
