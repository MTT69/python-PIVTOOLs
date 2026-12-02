"""The dot detector against its research oracle on the real calibration views.

`fixtures/dot_detector_oracle.npz` holds the research detector's output on every development real view of the
calibration data volume, frozen on 2 Dec 2026: per view its status, reason and anchoring, and the centres, centre
sigmas, drawing indices, lattices and levels of its marks. The package is a port of that detector, so it must give
the same status, reason, labels and order, and centres and sigmas equal to ORACLE_TOL_PX.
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
# A port of the same floating-point operations in the same order gives the same numbers; this bound only allows
# for a different BLAS summation order between machines.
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
def test_the_port_reproduces_the_research_detector_on_a_real_view(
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
