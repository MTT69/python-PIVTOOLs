"""Optional features an install offers, read from the backend's environment."""

from __future__ import annotations

import os

ACQUISITION_ENV_VAR = "PIVTOOLS_ACQUISITION"
"""Set to "1" where ``.pivraw`` acquisition runs are offered: the GUI's Image Type
dropdown and "Import acquisition run", and the image types a refused config names.
The reader and the schema accept ``.pivraw`` runs either way; this only keeps the
type out of view for everyone else. "1" means on, as ``PIVTOOLS_DEBUG``."""


def acquisition_runs_offered() -> bool:
    """Whether ``PIVTOOLS_ACQUISITION`` is ``"1"``, read at each call."""
    return os.environ.get(ACQUISITION_ENV_VAR) == "1"
