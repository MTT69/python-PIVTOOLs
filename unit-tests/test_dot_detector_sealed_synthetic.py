"""The dot detector's labels against exact render truth on the sealed synthetic calibration views.

The set (`sealed_synth_2026-11-16` on the calibration data volume) is 70 renders of the preset boards and of
user-defined boards, front and back sides, clean and with defocus, steep tilt, dim light and small marks, each with a
truth file giving every mark's projected circle centre and drawing label. It is held out: nothing in the detector
was tuned on it.

A returned dot is matched to the truth mark it sits on: the nearest rendered mark whose centre lies within half its
projected minor axis. Its (lattice, index, level) must equal that mark's. A wrong label is a whole-pitch calibration
error, so the test allows none, and no returned dot may sit off every mark.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from scipy.spatial import cKDTree

from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dots import OK, detect_dots

SET_FOLDER = "sealed_synth_2026-11-16"
BOARDS = Path(__file__).resolve().parent / "fixtures" / "dot_boards"


def _board(set_root: Path, preset: str) -> dict:
    """The shipped preset's drawing, a board kept as a test fixture, or the set's own drawing of a user-defined
    board."""
    if preset in boards.SHIPPED_PRESETS:
        return boards.load_preset(preset)
    for folder in (BOARDS, set_root / "boards"):
        path = folder / f"{preset}.yaml"
        if path.is_file():
            return yaml.safe_load(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no board drawing for preset {preset}")


def _label_errors(det, truth: dict) -> tuple[int, list[str]]:
    """(dots matched to a labelled mark, one line per wrong or off-mark dot)."""
    marks = truth["marks"]
    centre = np.array([m["truth_px"] for m in marks])
    radius = np.array(
        [0.5 * min(m["axes_px"]) if m.get("axes_px") else 0.0 for m in marks]
    )
    drawn = np.nonzero(
        np.array([bool(m.get("rendered")) for m in marks]) & (radius > 0)
    )[0]
    if len(det.points_px) == 0:
        return 0, []
    dist, near = cKDTree(centre[drawn]).query(det.points_px)
    matched, bad = 0, []
    for p, (d, q) in enumerate(zip(dist, near, strict=True)):
        m = marks[drawn[q]]
        if d > radius[drawn[q]]:
            bad.append(f"dot at {det.points_px[p].round(2).tolist()} sits on no mark")
            continue
        if m["shape"] not in ("dot", "ring"):
            continue
        matched += 1
        want = (m["lattice"], tuple(int(round(v)) for v in m["index"]), int(m["level"]))
        got = (
            str(det.lattice[p]),
            tuple(int(v) for v in det.index[p]),
            int(det.level[p]),
        )
        if got != want:
            bad.append(f"label {got} on mark {want}")
    return matched, bad


@pytest.mark.real_data
@pytest.mark.slow
def test_every_returned_dot_on_the_sealed_synthetic_views_carries_its_true_label(
    real_calibration_data,
):
    set_root = real_calibration_data / SET_FOLDER
    manifest = json.loads((set_root / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest["failed"], f"the set lists failed renders: {manifest['failed']}"
    total, problems, n_ok = 0, [], 0
    for row in manifest["images"]:
        img = np.asarray(tifffile.imread(set_root / row["image"]))
        det = detect_dots(img, _board(set_root, row["preset"]))
        if det.status == OK:
            n_ok += 1
            assert det.anchored, row["id"]
        truth = json.loads((set_root / row["truth"]).read_text(encoding="utf-8"))
        matched, bad = _label_errors(det, truth)
        total += matched
        problems += [f"{row['id']}: {b}" for b in bad]
    assert not problems, f"{len(problems)} wrong or off-mark dots:\n" + "\n".join(
        problems[:20]
    )
    assert n_ok and total, "no view returned a labelled dot"
