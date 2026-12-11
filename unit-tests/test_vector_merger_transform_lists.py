"""The merger blends camera trees into one field only when they lie in one frame.

A flip or rotation turns a camera's positions and vectors about the coordinate origin
and records the list on its coordinates.mat. Two cameras transformed with different
lists no longer share a frame, so blending them would mix two frames in one field:
the merger refuses, naming each camera and its list, before writing anything.
"""

from __future__ import annotations

from pathlib import Path

from test_transform_apply_to_all_after_clicks import (
    CAMERAS,
    N_FRAMES,
    VECTOR_FORMAT,
    _workspace,
)

from pivtools_gui.transforms.transform_production import TransformProcessor
from pivtools_gui.vector_merging.vector_merger import VectorMerger


def _merged_dir(base: Path) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / "Merged" / "instantaneous"


def _transform(base: Path, lists: dict) -> None:
    res = TransformProcessor(
        base_dir=base, camera_transforms=lists
    ).process_all_cameras()
    assert res["success"], res


def _merge(base: Path) -> dict:
    return VectorMerger(
        base,
        list(CAMERAS),
        type_name="instantaneous",
        num_frame_pairs=N_FRAMES,
        vector_format=VECTOR_FORMAT,
    ).run()


def test_cameras_transformed_with_different_lists_are_not_merged(tmp_path, monkeypatch):
    base = _workspace(tmp_path / "run", monkeypatch)
    _transform(base, {1: ["rotate_90_cw"]})

    res = _merge(base)

    assert not res["success"]
    assert "camera 1: rotate_90_cw" in res["error"]
    assert "camera 2: none" in res["error"]
    assert not _merged_dir(base).exists()


def test_cameras_transformed_with_one_list_are_merged(tmp_path, monkeypatch):
    base = _workspace(tmp_path / "run", monkeypatch)
    _transform(base, {cam: ["rotate_90_cw"] for cam in CAMERAS})

    res = _merge(base)

    assert res["success"], res
    assert res["processed_count"] == N_FRAMES
