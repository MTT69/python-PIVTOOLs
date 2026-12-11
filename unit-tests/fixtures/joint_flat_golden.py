"""A flat-board multi-camera calibration pinned to the numbers it gave before stepped boards
joined the multi-camera solve.

The stepped board's labels and 3D drawing positions enter the joint solve beside the flat
board's world grid, which must not move. :func:`solve` runs one fixed flat rig through the
shared driver (``joint_driver``): three cameras, four board positions of the QR7 preset, one
image tied by clicks on the same three dots, and fixed pixel noise so the answer is not
simply the truth. ``joint_flat_golden.npz`` holds what :func:`solve` returned on the code
before the change (python ``a3df7d62``, one OpenCV thread); a test compares the two.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict

import numpy as np

from fixtures import joint_views as J
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.joint_driver import (
    JointInputs,
    clicked_detector,
    label_joint_images,
    run_joint_from_inputs,
)

GOLDEN = Path(__file__).with_name("joint_flat_golden.npz")
CAMERAS = (1, 2, 3)
N_FRAMES = 4
# Camera 3 at position 2 needs clicks and is tied to camera 1 there by these three dots.
TIED = (3, 2)
PARTNER = (1, 2)
PAIR_DOTS = ((8, 9), (9, 9), (8, 8))
# Pixel noise (px, standard deviation) and its seed: enough to move the solve off the truth.
NOISE_PX = 0.2
NOISE_SEED = 7


def _rig():
    """The rig's images, its detections (noisy, camera 3 at position 2 needing clicks) and
    the saved inputs tying that image to camera 1."""
    imgs = J.rig(N_FRAMES, CAMERAS)
    rng = np.random.default_rng(NOISE_SEED)
    dets = {}
    for c in CAMERAS:
        dets[c] = []
        for f in range(1, N_FRAMES + 1):
            det = J.labelled(imgs[(c, f)])
            noise = rng.normal(0.0, NOISE_PX, det.image_points.shape)
            dets[c].append(
                dataclasses.replace(det, image_points=det.image_points + noise)
            )
    dets[TIED[0]][TIED[1] - 1] = J.needs_clicks()
    tied_clicks = CR.clicked_record(
        J.request(imgs[TIED], *PAIR_DOTS), J.clicked(imgs[TIED], *PAIR_DOTS)[0]
    )
    partner_det = dets[PARTNER[0]][PARTNER[1] - 1]
    partner_clicks = J.labelled_record(partner_det, imgs[PARTNER], *PAIR_DOTS)
    inputs = JointInputs(
        pairings=[J.pairing(PARTNER, partner_clicks, TIED, tied_clicks)]
    )
    return imgs, dets, inputs


def solve(tmp_path: Path) -> Dict[str, np.ndarray]:
    """The flat rig's labels and solve, as arrays: ``index_{c}_{f}`` per placed image (the
    joint solve's view key, ``f`` 0-based), and per camera ``K_c``, ``dist_c``, ``R_c``,
    ``t_c``; ``board_index``, ``board_xyz`` and ``rms`` of the saved record.

    ``click_records.detect_clicked`` must be the truth stand-in (``joint_views.detect_clicked``).
    """
    imgs, dets, inputs = _rig()

    def load(camera: int, frame: int):
        return imgs[(camera, frame)]

    detect = clicked_detector(load, J.PARAMS)
    grid = label_joint_images(dets, J.PARAMS, detect, 1, inputs)
    assert not grid.errors, grid.errors
    out = run_joint_from_inputs(
        dets,
        {c: J.IMAGE_SIZE for c in CAMERAS},
        inputs=inputs,
        datum_frame=1,
        detect_clicked=detect,
        source=tmp_path,
        board="dotboard",
        model_type="pinhole",
        spacing_mm=J.PITCH_MM,
        dt=1.0,
        cameras=list(CAMERAS),
        n_views=N_FRAMES,
        board_params=J.PARAMS,
        # Set, as a new source stores it: every flat camera has three images or more, so
        # the solve still fits every k2.
        few_view_fix_k2=True,
    )
    record = rec.load_joint(out.paths[0])
    assert record.k2_fixed_cameras == []
    arrays: Dict[str, np.ndarray] = {"rms": np.array(out.rms_px)}
    for (c, v), index in grid.index.items():
        arrays[f"index_{c}_{v}"] = np.asarray(index)
    for c in CAMERAS:
        m = record.models[c]
        arrays[f"K_{c}"] = np.asarray(m.K)
        arrays[f"dist_{c}"] = np.asarray(m.dist)
        arrays[f"R_{c}"] = np.asarray(m.R)
        arrays[f"t_{c}"] = np.asarray(m.t)
    keys = sorted(record.board)
    arrays["board_index"] = np.asarray(keys, dtype=np.int64)
    arrays["board_xyz"] = np.asarray([record.board[k] for k in keys])
    return arrays
