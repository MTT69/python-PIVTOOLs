"""A regression lock on the dot detector's output on the real calibration views.

`fixtures/dot_detector_oracle.npz` holds this detector's own output on every development real view of the
calibration data volume, frozen from an earlier build: per view its status, reason and anchoring, and the centres, centre
sigmas, drawing indices, lattices and levels of its marks. The detector frozen fits each mark's outline on its
whole edge band and drops a mark by the relative consistency test alone. The detector since keeps any mark missed
by at most MIN_MISS_PX (0.1 px) whatever the relative test says; no mark of these views is restored by it, so the
fixture stands unchanged.

The detector began as an exact port of a research detector, and was proven equal to it on these views at commit
30a846f. Since then it departs from that code on purpose, so this fixture no longer pins research equality. It
pins the decided detector: any change to status, reason, labels or order, or to a centre or sigma beyond
ORACLE_TOL_PX, is a change in behaviour and must come with a re-freeze and its reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from pivtools_core.image_handling.readers.im7_reader import read_im7
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dots import detect_dots

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ORACLE = np.load(FIXTURES / "dot_detector_oracle.npz")
MANIFEST = json.loads(str(ORACLE["manifest"]))
# The same code gives the same numbers; this bound only allows for a different BLAS summation order between machines.
ORACLE_TOL_PX = 1e-9


def _board(name: str) -> dict:
    """The view's board drawing: a shipped preset, or a board that ships with no preset
    (kept as a test fixture)."""
    if name in boards.SHIPPED_PRESETS:
        return boards.load_preset(name)
    return yaml.safe_load(
        (FIXTURES / "dot_boards" / f"{name}.yaml").read_text(encoding="utf-8")
    )


def _image(root: Path, row: dict) -> np.ndarray:
    """The view's pixels exactly as stored (an .im7 frame, or a TIFF)."""
    path = root / row["path"]
    if path.suffix.lower() == ".im7":
        pixels = np.asarray(read_im7(path)[1])
        return pixels if row["frame"] is None else pixels[row["frame"]]
    assert row["frame"] is None, f"{row['id']}: frame index on a non-im7 file"
    return np.asarray(tifffile.imread(path))


@pytest.mark.real_data
@pytest.mark.slow
@pytest.mark.parametrize(
    "row", MANIFEST["views"], ids=[r["id"] for r in MANIFEST["views"]]
)
def test_the_detector_reproduces_its_frozen_output_on_a_real_view(
    real_calibration_data, row
):
    img = _image(real_calibration_data, row)
    assert img.ndim == 2, f"{row['id']}: image shape {img.shape}"
    det = detect_dots(img, _board(row["board"]))
    assert (det.status, det.reason, det.anchored) == (
        row["status"],
        row["reason"],
        row["anchored"],
    )
    key = row["id"]
    np.testing.assert_array_equal(det.index, ORACLE[f"{key}|index"])
    np.testing.assert_array_equal(det.lattice, ORACLE[f"{key}|lattice"])
    np.testing.assert_array_equal(det.level, ORACLE[f"{key}|level"])
    np.testing.assert_allclose(
        det.points_px, ORACLE[f"{key}|points_px"], rtol=0, atol=ORACLE_TOL_PX
    )
    np.testing.assert_allclose(
        det.sigma_px, ORACLE[f"{key}|sigma_px"], rtol=0, atol=ORACLE_TOL_PX
    )
