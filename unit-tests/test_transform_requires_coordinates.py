"""A transform refuses a run folder without its coordinates, before changing anything.

Every run folder gets coordinates.mat before correlation (and the calibration apply
and the merger write theirs), so a folder without it, or with no ``coordinates`` in
it, is damaged or incomplete. Transforming its vectors and not its coordinates would
leave the two out of step without a word, so each transform path refuses it by name
and leaves the vector files as they were.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config
from fixtures.vector_sets import write_vector_set

from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    load_mat_for_transform,
    save_mat_from_transform,
)
from pivtools_gui.transforms.transform_production import TransformProcessor

N_FRAMES = 3
CAMERAS = (1, 2)
VECTOR_FORMAT = "%05d.mat"
PASSES = (None, (3, 4))


def _cam_dir(base: Path, cam: int) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / "instantaneous"


def _snapshot(base: Path) -> Dict[Path, bytes]:
    return {p: p.read_bytes() for p in sorted(base.rglob("*.mat"))}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Two calibrated cameras of three frames, with config.yaml in the working
    folder, which every transform reads and writes."""
    make_test_config(
        tmp_path,
        {
            "paths": {
                "base_paths": [str(tmp_path)],
                "camera_count": len(CAMERAS),
                "camera_numbers": list(CAMERAS),
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(tmp_path)
    for cam in CAMERAS:
        write_vector_set(_cam_dir(tmp_path, cam), N_FRAMES, PASSES, with_ensemble=False)
        _keep_calibrated_fields(_cam_dir(tmp_path, cam))
    return tmp_path


# The fields the calibration apply writes into a calibrated instantaneous frame.
CALIBRATED_FIELDS = ("ux", "uy", "b_mask")


def _keep_calibrated_fields(data_dir: Path) -> None:
    """Cut each frame of the uncalibrated-layout set down to the fields a calibrated
    frame holds, the only frames a transform acts on."""
    for k in range(1, N_FRAMES + 1):
        frame = data_dir / (VECTOR_FORMAT % k)
        result = load_mat_for_transform(frame)["piv_result"]
        kept = np.empty(result.shape, dtype=[(f, object) for f in CALIBRATED_FIELDS])
        for i, run in enumerate(result.flat):
            for f in CALIBRATED_FIELDS:
                kept.flat[i][f] = getattr(run, f)
        save_mat_from_transform(frame, {"piv_result": kept})


def _remove_coordinates(base: Path, cam: int) -> Path:
    path = _cam_dir(base, cam) / "coordinates.mat"
    path.unlink()
    return path


def _empty_coordinates(base: Path, cam: int) -> Path:
    """A coordinates.mat holding no ``coordinates`` variable."""
    path = _cam_dir(base, cam) / "coordinates.mat"
    scipy.io.savemat(str(path), {"something_else": 1.0})
    return path


BREAKAGES = {"missing": _remove_coordinates, "no coordinates": _empty_coordinates}


@pytest.mark.parametrize("break_it", BREAKAGES.values(), ids=BREAKAGES.keys())
def test_the_viewer_refuses_to_transform_a_frame(tree, break_it):
    path = break_it(tree, 1)
    before = _snapshot(tree)
    config_before = (tree / "config.yaml").read_bytes()

    res = VectorTransformProcessor(
        base_path=tree, transformations=["rotate_90_cw"], camera=1
    ).transform_single_frame(frame=1, camera=1, transformation="rotate_90_cw")

    assert not res["success"]
    assert str(path) in res["error"]
    assert _snapshot(tree) == before
    assert (tree / "config.yaml").read_bytes() == config_before


@pytest.mark.parametrize("break_it", BREAKAGES.values(), ids=BREAKAGES.keys())
def test_the_viewer_refuses_to_apply_to_a_camera_before_changing_any(tree, break_it):
    """Camera 2 is broken: no frame of either camera beyond the one already
    transformed on screen is touched."""
    res = VectorTransformProcessor(
        base_path=tree, transformations=["flip_ud"], camera=1
    ).transform_single_frame(frame=1, camera=1, transformation="flip_ud")
    assert res["success"], res
    path = break_it(tree, 2)
    before = _snapshot(tree)

    res = VectorTransformProcessor(
        base_path=tree, transformations=[]
    ).transform_all_frames(source_frame=1, source_camera=1, cameras=list(CAMERAS))

    assert not res["success"]
    assert str(path) in res["error"]
    assert _snapshot(tree) == before


@pytest.mark.parametrize("break_it", BREAKAGES.values(), ids=BREAKAGES.keys())
def test_the_viewer_refuses_to_clear_a_frame(tree, break_it):
    res = VectorTransformProcessor(
        base_path=tree, transformations=["flip_lr"], camera=1
    ).transform_single_frame(frame=1, camera=1, transformation="flip_lr")
    assert res["success"], res
    path = break_it(tree, 1)
    before = _snapshot(tree)

    res = VectorTransformProcessor(
        base_path=tree, transformations=[], camera=1
    ).clear_transformations(frame=1, camera=1)

    assert not res["success"]
    assert str(path) in res["error"]
    assert _snapshot(tree) == before


@pytest.mark.parametrize("break_it", BREAKAGES.values(), ids=BREAKAGES.keys())
def test_the_cli_refuses_a_camera(tree, break_it):
    path = break_it(tree, 1)
    before = _snapshot(tree)

    res = TransformProcessor(
        base_dir=tree, camera_transforms={1: ["rotate_90_cw"]}
    ).process_camera(1)

    assert not res["success"]
    assert str(path) in res["error"]
    assert _snapshot(tree) == before


@pytest.mark.parametrize("kind", ["instantaneous", "ensemble"])
def test_the_cli_refuses_a_tree_with_coordinates_and_no_vector_files(tree, kind):
    """Coordinates turned alone, with no vectors to turn with them, would be out of
    step with the vectors written later: the tree is refused by name before
    coordinates.mat is touched."""
    data_dir = _cam_dir(tree, 1).parent / kind
    if kind == "ensemble":
        data_dir.mkdir()
        (data_dir / "coordinates.mat").write_bytes(
            (_cam_dir(tree, 1) / "coordinates.mat").read_bytes()
        )
    else:
        for k in range(1, N_FRAMES + 1):
            (data_dir / (VECTOR_FORMAT % k)).unlink()
    before = _snapshot(tree)

    res = TransformProcessor(
        base_dir=tree, camera_transforms={1: ["rotate_90_cw"]}, type_name=kind
    ).process_camera(1)

    assert not res["success"], res
    assert str(data_dir) in res["error"] and "no vector files" in res["error"]
    assert _snapshot(tree) == before
