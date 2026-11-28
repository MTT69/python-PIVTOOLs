"""A taper name the pipeline does not support must raise before any correlation runs.

``blackman`` and ``gaussiantop`` are removed: ``gaussiantop`` returns no valid vector on
clean images and ``blackman`` moves vectors by 0.028 px under a pedestal (measured
14 Nov 2026). Once removed they are unknown names, and an unknown
name must fail loudly, not fall through to some default. ``nonsense`` is the control, a
name that was never valid.

The test accepts the raise at either place a user meets it: reading
``Config.window_type`` / ``Config.ensemble_window_type``, or constructing the correlator.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
import yaml
from accuracy_fields import template_config

pytestmark = pytest.mark.accuracy

NAMES = ["blackman", "gaussiantop", "nonsense"]
# Larger than the template's first window (128 px), so no other check raises first.
FRAME_SIDE_PX = 256


def _config(tmp_path, section, name):
    """A template config whose only problem is ``section.window_type = name``.

    The template helper refuses a bad name, so the valid config is written first
    and the name is set in the file after.
    """
    from pivtools_core.config import Config

    src = tmp_path / "src"
    src.mkdir()
    blank = np.zeros((FRAME_SIDE_PX, FRAME_SIDE_PX), np.uint16)
    tifffile.imwrite(src / "B00001_A.tif", blank)
    tifffile.imwrite(src / "B00001_B.tif", blank)
    path = template_config(tmp_path, src, 1)
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc[section]["window_type"] = name
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return Config(path=str(path))


def _raises_for_the_taper(build, name) -> bool:
    """True only for a ValueError that names the taper; any other error propagates.

    With 64 px frames the template's 128 px window raised a ValueError first, so a bare
    ``except ValueError`` passed every case for the wrong reason.
    """
    try:
        build()
    except ValueError as exc:
        if name.lower() not in str(exc).lower():
            raise
        return True
    return False


@pytest.mark.parametrize("name", NAMES)
def test_instantaneous_unknown_taper_raises(tmp_path, name):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )

    def build():
        config = _config(tmp_path, "instantaneous_piv", name)
        _ = config.window_type
        InstantaneousCorrelatorCPU(config, camera=1)

    assert _raises_for_the_taper(build, name), (
        f"instantaneous window_type {name!r} was accepted"
    )


@pytest.mark.parametrize("name", NAMES)
def test_ensemble_unknown_taper_raises(tmp_path, name):
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU

    def build():
        config = _config(tmp_path, "ensemble_piv", name)
        _ = config.ensemble_window_type
        EnsembleCorrelatorCPU(config, camera=1)

    assert _raises_for_the_taper(build, name), (
        f"ensemble window_type {name!r} was accepted"
    )
