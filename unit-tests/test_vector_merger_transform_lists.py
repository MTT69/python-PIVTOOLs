"""The merger blends camera trees into one field only when they lie in one frame.

A flip or rotation turns a camera's positions and vectors about the coordinate origin
and records the list on its coordinates.mat. Two cameras transformed with different
lists no longer share a frame, so blending them would mix two frames in one field:
the merger refuses, naming each camera and its list, before writing anything.

Cameras sharing one list merge into a tree in that frame, so the merged files record
the list as the transforms do, and ``pivtools-cli transform`` given the same list on the
Merged tree finds it already transformed. A camera holding a viewer preview has
coordinates turned by the preview while its record describes the data before it, so
the merge waits for the preview to be applied to all frames or cleared. The
single-frame merge the GUI offers follows the same rules.
"""

from __future__ import annotations

from pathlib import Path

from fixtures.backend_app import backend_client
from test_transform_apply_to_all_after_clicks import (
    CAMERAS,
    N_FRAMES,
    VECTOR_FORMAT,
    _click,
    _workspace,
)

from pivtools_gui.transforms.transform_operations import (
    APPLIED_KEY,
    COORDINATES_FILENAME,
    PREVIEW_HELD,
    load_mat_for_transform,
)
from pivtools_gui.transforms.transform_production import TransformProcessor
from pivtools_gui.vector_merging.app.views import merging_bp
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


def _snapshot(folder: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*.mat"))}


def test_a_merged_tree_records_the_cameras_list_so_the_cli_leaves_it(
    tmp_path, monkeypatch
):
    base = _workspace(tmp_path / "run", monkeypatch)
    ops = ["rotate_90_cw"]
    _transform(base, {cam: ops for cam in CAMERAS})
    assert _merge(base)["success"]
    merged = _merged_dir(base)
    for name in [COORDINATES_FILENAME, VECTOR_FORMAT % 1]:
        assert load_mat_for_transform(merged / name)[APPLIED_KEY] == ops[0], name
    before = _snapshot(merged)

    res = TransformProcessor(
        base_dir=base, camera_transforms={cam: ops for cam in CAMERAS}, use_merged=True
    ).process_merged()

    assert res["success"], res
    assert res["already_transformed_files"] == N_FRAMES
    assert res["transformed_files"] == 0
    assert _snapshot(merged) == before


def test_a_camera_holding_a_preview_is_not_merged(tmp_path, monkeypatch):
    base = _workspace(tmp_path / "run", monkeypatch)
    _click(base, 2, 2, "flip_ud")

    res = _merge(base)

    assert not res["success"]
    assert "camera 2: " + PREVIEW_HELD.format(frames="frame 2 holds") in res["error"]
    assert not _merged_dir(base).exists()


def test_the_single_frame_merge_refuses_cameras_transformed_with_different_lists(
    tmp_path, monkeypatch
):
    base = _workspace(tmp_path / "run", monkeypatch)
    _transform(base, {1: ["rotate_90_cw"]})

    res = backend_client(merging_bp).post(
        "/merge_vectors/merge_one", json={"frame_idx": 1, "cameras": list(CAMERAS)}
    )

    assert res.status_code == 400, res.get_json()
    assert "camera 1: rotate_90_cw; camera 2: none" in res.get_json()["error"]
    assert not _merged_dir(base).exists()


def test_the_single_frame_merge_records_the_cameras_list(tmp_path, monkeypatch):
    base = _workspace(tmp_path / "run", monkeypatch)
    _transform(base, {cam: ["rotate_90_cw"] for cam in CAMERAS})

    res = backend_client(merging_bp).post(
        "/merge_vectors/merge_one", json={"frame_idx": 1, "cameras": list(CAMERAS)}
    )

    assert res.status_code == 200, res.get_json()
    merged = _merged_dir(base)
    for name in [COORDINATES_FILENAME, VECTOR_FORMAT % 1]:
        assert load_mat_for_transform(merged / name)[APPLIED_KEY] == "rotate_90_cw"
