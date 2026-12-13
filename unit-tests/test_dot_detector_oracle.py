"""A regression lock on the dot detector's output on the real calibration views.

`fixtures/dot_detector_oracle.npz` holds this detector's own output on every development real view of the
calibration data volume, frozen from an earlier build: per view its status, reason and anchoring, and the centres, centre
sigmas, drawing indices, lattices and levels of its marks. The detector frozen fits each mark's outline on its
whole edge band and drops a mark by the relative consistency test alone. The detector since keeps any mark missed
by at most MIN_MISS_PX (0.1 px) whatever the relative test says; no mark of these views is restored by it, so the
fixture stands unchanged.

The detector began as an exact port of a research detector, and was proven equal to it on these views at commit
30a846f. Since then it departs from that code on purpose, so this fixture no longer pins research equality. It
pins the decided detector: any change to status, reason or the set of labels, or to a centre or sigma beyond
the bounds measured between two machines (`fixtures/dot_labels.py`), is a change in behaviour and must come with a
re-freeze and its reason. Marks are matched by label, not by row: the row order differs between machines on the
same code (`fixtures/dot_labels.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from fixtures.dot_labels import CENTRE_TOL_PX, SIGMA_RTOL, frozen_order

from pivtools_core.image_handling.readers.im7_reader import read_im7
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dots import detect_dots

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ORACLE = np.load(FIXTURES / "dot_detector_oracle.npz")
MANIFEST = json.loads(str(ORACLE["manifest"]))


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
    order = frozen_order(
        det,
        ORACLE[f"{key}|index"],
        ORACLE[f"{key}|lattice"],
        ORACLE[f"{key}|level"],
        key,
    )
    np.testing.assert_allclose(
        np.asarray(det.points_px)[order],
        ORACLE[f"{key}|points_px"],
        rtol=0,
        atol=CENTRE_TOL_PX,
    )
    np.testing.assert_allclose(
        np.asarray(det.sigma_px)[order],
        ORACLE[f"{key}|sigma_px"],
        rtol=SIGMA_RTOL,
        atol=0,
    )
