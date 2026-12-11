"""Files transformed under older rules are refused, not built on.

The rules of a flip and rotation changed: each is now one map of the plane applied to
positions, velocities and stresses together, where before it moved the arrays and
left the velocity components (and, for a flip, the coordinates) as they were. A frame
left mid-transform by an older PIVTOOLs (its pending list and backup, or the
coordinates' backup, with no record of the current rules) would mix the two if more
transforms were composed on it. So every file a transform writes records the rules
(``transform_rules``), and the viewer, its batch and the CLI refuse a file holding
an older transform with one sentence. Clearing the transforms still works on it.

The frame worker refuses by name only what it can name: a file it cannot read or
write, and the refusals above. Any other fault is raised to the caller, never reported
as a refused frame.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config

from pivtools_cli import cli
from pivtools_core.config import get_config
from pivtools_core.config_schema import ConfigRefused, template_document
from pivtools_core.transform_rules import TRANSFORMS_RULES_VERSION_KEY
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms import transform_operations as TO
from pivtools_gui.transforms import transform_production as TP
from pivtools_gui.transforms.transform_operations import (
    PENDING_KEY,
    TRANSFORM_RULES_KEY,
    TRANSFORM_RULES_VERSION,
    load_mat_for_transform,
    pending_transformations_to_saveable,
)
from pivtools_gui.transforms.transform_production import TransformProcessor

N_FRAMES = 3
CAMERAS = (1, 2)
VECTOR_FORMAT = "B%05d.mat"
SHAPE = (3, 4)
OLDER_RULES = (
    "transformed by an older PIVTOOLs: clear the transforms and apply them again"
)


def _cam_dir(base: Path, cam: int) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / "instantaneous"


def _runs(per_run: Dict[str, List[np.ndarray]]) -> np.ndarray:
    st = np.empty((1, 2), dtype=[(k, object) for k in per_run])
    for k, values in per_run.items():
        for i, v in enumerate(values):
            st[k][0, i] = v
    return st


def _write_tree(base: Path) -> None:
    """Two calibrated cameras: pass 0 empty, pass 1 a 3x4 grid laid out like camera 1."""
    empty = np.empty((0, 0))
    rows, cols = np.indices(SHAPE).astype(np.float64)
    for cam in CAMERAS:
        out = _cam_dir(base, cam)
        out.mkdir(parents=True)
        scipy.io.savemat(
            str(out / "coordinates.mat"),
            {
                "coordinates": _runs(
                    {"x": [empty, 10.0 * cam + cols], "y": [empty, 5.0 - rows]}
                )
            },
        )
        for frame in range(1, N_FRAMES + 1):
            code = rows * 10 + cols + 100 * frame
            fields = {
                "ux": [empty, code],
                "uy": [empty, -code],
                "b_mask": [empty, np.zeros(SHAPE, dtype=np.uint8)],
            }
            scipy.io.savemat(
                str(out / (VECTOR_FORMAT % frame)), {"piv_result": _runs(fields)}
            )


def _leave_mid_transform_by_older_rules(base: Path, cam: int = 1, frame: int = 1):
    """What an older PIVTOOLs left after one click: the frame's pending list and
    backup, and the coordinates' backup, with no record of the rules."""
    out = _cam_dir(base, cam)
    frame_file = out / (VECTOR_FORMAT % frame)
    mat = scipy.io.loadmat(str(frame_file))
    scipy.io.savemat(
        str(frame_file),
        {
            "piv_result": mat["piv_result"],
            "piv_result_original": mat["piv_result"],
            PENDING_KEY: pending_transformations_to_saveable(["rotate_90_cw"]),
        },
    )
    coords_file = out / "coordinates.mat"
    coords = scipy.io.loadmat(str(coords_file))
    scipy.io.savemat(
        str(coords_file),
        {
            "coordinates": coords["coordinates"],
            "coordinates_original": coords["coordinates"],
        },
    )


def _snapshot(base: Path) -> Dict[Path, bytes]:
    return {p: p.read_bytes() for p in sorted(base.rglob("*.mat"))}


@pytest.fixture
def tree(tmp_path, monkeypatch):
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
    _write_tree(tmp_path)
    return tmp_path


def _click(base: Path, name: str, frame: int = 1, cam: int = 1) -> dict:
    return VectorTransformProcessor(
        base_path=base, transformations=[name], camera=cam
    ).transform_single_frame(frame=frame, camera=cam, transformation=name)


def _batch(base: Path) -> dict:
    return VectorTransformProcessor(
        base_path=base, transformations=[]
    ).transform_all_frames(source_frame=1, source_camera=1, cameras=list(CAMERAS))


def _rules(path: Path):
    return load_mat_for_transform(path).get(TRANSFORM_RULES_KEY)


# ---------------------------------------------------------------------------
# Every file a transform writes records the rules
# ---------------------------------------------------------------------------


def test_a_clicked_transform_records_the_rules_on_the_frame_and_coordinates(tree):
    assert _click(tree, "rotate_90_cw")["success"]
    out = _cam_dir(tree, 1)
    assert _rules(out / (VECTOR_FORMAT % 1)) == TRANSFORM_RULES_VERSION
    assert _rules(out / "coordinates.mat") == TRANSFORM_RULES_VERSION


def test_the_batch_records_the_rules_on_every_file_it_writes(tree):
    assert _click(tree, "flip_ud")["success"]
    res = _batch(tree)
    assert res["success"], res
    for cam in CAMERAS:
        for path in sorted(_cam_dir(tree, cam).glob("*.mat")):
            assert _rules(path) == TRANSFORM_RULES_VERSION, path


def test_the_cli_records_the_rules_on_every_file_it_writes(tree):
    res = TransformProcessor(
        base_dir=tree, camera_transforms={1: ["flip_lr"]}
    ).process_camera(1)
    assert res["success"], res
    for path in sorted(_cam_dir(tree, 1).glob("*.mat")):
        assert _rules(path) == TRANSFORM_RULES_VERSION, path


# ---------------------------------------------------------------------------
# A file an older PIVTOOLs left mid-transform is refused, and nothing is written
# ---------------------------------------------------------------------------


def test_a_click_on_a_frame_transformed_by_older_rules_is_refused(tree):
    _leave_mid_transform_by_older_rules(tree)
    before = _snapshot(tree)
    res = _click(tree, "flip_ud")
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert _snapshot(tree) == before


def test_a_click_on_another_frame_beside_older_coordinates_is_refused(tree):
    """The coordinates' backup alone shows an older transform of the camera."""
    _leave_mid_transform_by_older_rules(tree, frame=1)
    before = _snapshot(tree)
    res = _click(tree, "flip_ud", frame=2)
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert _snapshot(tree) == before


def test_the_batch_from_a_frame_transformed_by_older_rules_is_refused(tree):
    _leave_mid_transform_by_older_rules(tree)
    before = _snapshot(tree)
    res = _batch(tree)
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert _snapshot(tree) == before


def test_the_batch_refuses_another_camera_transformed_by_older_rules(tree):
    assert _click(tree, "flip_ud")["success"]
    _leave_mid_transform_by_older_rules(tree, cam=2, frame=2)
    before = _snapshot(tree)
    res = _batch(tree)
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert _snapshot(tree) == before


def test_the_cli_refuses_a_camera_transformed_by_older_rules(tree):
    _leave_mid_transform_by_older_rules(tree)
    before = _snapshot(tree)
    res = TransformProcessor(
        base_dir=tree, camera_transforms={1: ["flip_lr"]}
    ).process_camera(1)
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert _snapshot(tree) == before


def test_a_frame_recording_other_rules_is_refused(tree):
    assert _click(tree, "flip_ud")["success"]
    frame_file = _cam_dir(tree, 1) / (VECTOR_FORMAT % 1)
    mat = scipy.io.loadmat(str(frame_file))
    mat[TRANSFORM_RULES_KEY] = np.int32(TRANSFORM_RULES_VERSION - 1)
    scipy.io.savemat(
        str(frame_file), {k: v for k, v in mat.items() if not k.startswith("__")}
    )
    res = _click(tree, "flip_ud")
    assert not res["success"]
    assert OLDER_RULES in res["error"]


def test_clearing_a_frame_transformed_by_older_rules_restores_it(tree):
    out = _cam_dir(tree, 1)
    original_frame = scipy.io.loadmat(str(out / (VECTOR_FORMAT % 1)))["piv_result"]
    _leave_mid_transform_by_older_rules(tree)
    res = VectorTransformProcessor(
        base_path=tree, transformations=[], camera=1
    ).clear_transformations(frame=1, camera=1)
    assert res["success"], res
    restored = load_mat_for_transform(out / (VECTOR_FORMAT % 1))
    assert "piv_result_original" not in restored
    np.testing.assert_array_equal(
        np.asarray(restored["piv_result"][1].ux), original_frame["ux"][0, 1]
    )
    assert "coordinates_original" not in load_mat_for_transform(out / "coordinates.mat")
    # The frame is then transformed under the current rules.
    assert _click(tree, "flip_ud")["success"]


def test_the_batch_names_a_frame_transformed_by_older_rules_and_leaves_it(tree):
    """A frame holding an older transform beside coordinates that hold none is found
    only when its worker reads it: the frame is left as it was and the job fails
    naming it and why."""
    _leave_mid_transform_by_older_rules(tree, frame=2)
    coords_file = _cam_dir(tree, 1) / "coordinates.mat"
    coords = scipy.io.loadmat(str(coords_file))
    scipy.io.savemat(str(coords_file), {"coordinates": coords["coordinates"]})
    old_frame = _cam_dir(tree, 1) / (VECTOR_FORMAT % 2)
    before = old_frame.read_bytes()

    assert _click(tree, "flip_ud")["success"]
    res = _batch(tree)
    assert not res["success"]
    assert str(old_frame) in res["error"] and OLDER_RULES in res["error"]
    assert old_frame.read_bytes() == before


# ---------------------------------------------------------------------------
# A frame refused on its own stops the transform before anything is written
# ---------------------------------------------------------------------------


def _refusable_frame(base: Path, cam: int, frame: int, cause: str) -> None:
    """Make one frame one the transform refuses on its own: recording older rules,
    holding a field no rule covers, or holding a grid field off the vector grid."""
    path = _cam_dir(base, cam) / (VECTOR_FORMAT % frame)
    mat = scipy.io.loadmat(str(path))
    fields = {k: list(mat["piv_result"][k][0]) for k in mat["piv_result"].dtype.names}
    extra = {}
    if cause == "older_rules":
        extra[TRANSFORM_RULES_KEY] = np.int32(TRANSFORM_RULES_VERSION - 1)
    elif cause == "unknown_field":
        fields["vorticity_guess"] = [np.empty((0, 0)), np.ones(SHAPE)]
    else:
        fields["b_mask"] = [np.empty((0, 0)), np.zeros((SHAPE[0] + 1, SHAPE[1]))]
    scipy.io.savemat(str(path), {"piv_result": _runs(fields), **extra})


REFUSAL_CAUSES = ("older_rules", "unknown_field", "off_grid_field")


@pytest.mark.parametrize("cause", REFUSAL_CAUSES)
def test_the_cli_writes_nothing_when_one_frame_is_refused(tree, cause):
    _refusable_frame(tree, cam=1, frame=N_FRAMES, cause=cause)
    before = _snapshot(tree)

    res = TransformProcessor(
        base_dir=tree, camera_transforms={1: ["rotate_90_cw"]}
    ).process_camera(1)

    assert not res["success"]
    assert str(_cam_dir(tree, 1) / (VECTOR_FORMAT % N_FRAMES)) in res["error"]
    assert _snapshot(tree) == before


@pytest.mark.parametrize("cause", REFUSAL_CAUSES)
def test_the_batch_writes_nothing_when_one_frame_is_refused(tree, cause):
    assert _click(tree, "rotate_90_cw")["success"]
    _refusable_frame(tree, cam=2, frame=N_FRAMES, cause=cause)
    before = _snapshot(tree)

    res = _batch(tree)

    assert not res["success"]
    assert str(_cam_dir(tree, 2) / (VECTOR_FORMAT % N_FRAMES)) in res["error"]
    assert _snapshot(tree) == before


# ---------------------------------------------------------------------------
# A transform list config.yaml holds from an older PIVTOOLs is refused
# ---------------------------------------------------------------------------

OLDER_LIST = (
    "this transform list was saved by an older PIVTOOLs, whose flips and rotations "
    "moved only the arrays: clear it and set the transforms again"
)


def _config_lists(lists: Dict[int, List[str]], rules_version=None) -> None:
    """config.yaml's transform lists as an older PIVTOOLs left them: no rules
    version, or the one given."""
    config = get_config()
    block = config.data["transforms"]
    block["cameras"] = {cam: {"operations": ops} for cam, ops in lists.items()}
    if rules_version is None:
        block.pop(TRANSFORMS_RULES_VERSION_KEY, None)
    else:
        block[TRANSFORMS_RULES_VERSION_KEY] = rules_version
    config.save()


def _saved_rules_version():
    return get_config(refresh=True).data["transforms"].get(TRANSFORMS_RULES_VERSION_KEY)


def _cli(*options: str) -> int:
    with mock.patch.object(sys, "argv", ["pivtools-cli", "transform", *options]):
        with pytest.raises(SystemExit) as info:
            cli.main()
    return info.value.code


@pytest.mark.parametrize("version", [None, TRANSFORM_RULES_VERSION - 1])
def test_the_cli_refuses_a_configured_list_saved_under_older_rules(
    tree, capsys, version
):
    _config_lists({1: ["rotate_90_cw"]}, rules_version=version)
    before = _snapshot(tree)

    assert _cli("--camera", "1") == 1

    assert OLDER_LIST in capsys.readouterr().err
    assert _snapshot(tree) == before


def test_the_cli_applies_a_list_saved_under_the_current_rules(tree):
    _config_lists({1: ["rotate_90_cw"]}, rules_version=TRANSFORM_RULES_VERSION)
    assert _cli("--camera", "1") == 0


def test_a_click_beside_a_list_saved_under_older_rules_is_refused(tree):
    _config_lists({2: ["flip_ud"]})
    before = _snapshot(tree)

    with pytest.raises(ConfigRefused, match=OLDER_LIST):
        _click(tree, "rotate_90_cw")

    assert _snapshot(tree) == before


def test_a_click_saves_its_list_with_the_rules_version(tree):
    _config_lists({})
    assert _click(tree, "rotate_90_cw")["success"]
    assert _saved_rules_version() == TRANSFORM_RULES_VERSION
    assert get_config().transforms_cameras == {1: ["rotate_90_cw"]}


def test_clearing_lists_saved_under_older_rules_lets_the_transforms_be_set_again(
    tree,
):
    _config_lists({1: ["flip_ud"], 2: ["flip_lr"]})
    config = get_config()
    for cam in CAMERAS:
        config.clear_camera_transforms(cam)
    config.save()

    assert _click(tree, "rotate_90_cw")["success"]
    assert _saved_rules_version() == TRANSFORM_RULES_VERSION


def test_a_fresh_config_records_the_rules_version():
    assert (
        template_document()["transforms"][TRANSFORMS_RULES_VERSION_KEY]
        == TRANSFORM_RULES_VERSION
    )


# ---------------------------------------------------------------------------
# The refusal names its cause: older, newer or a damaged record
# ---------------------------------------------------------------------------


def _record_rules(base: Path, value) -> None:
    """Frame 1 of camera 1, transformed and then re-saved recording ``value`` as its
    rules (as MATLAB re-saves a number: a double)."""
    assert _click(base, "flip_ud")["success"]
    frame_file = _cam_dir(base, 1) / (VECTOR_FORMAT % 1)
    mat = scipy.io.loadmat(str(frame_file))
    mat[TRANSFORM_RULES_KEY] = value
    scipy.io.savemat(
        str(frame_file), {k: v for k, v in mat.items() if not k.startswith("__")}
    )


def test_a_frame_recording_newer_rules_is_refused_as_newer(tree):
    _record_rules(tree, np.int32(TRANSFORM_RULES_VERSION + 1))
    res = _click(tree, "flip_ud")
    assert not res["success"]
    assert "transformed by a newer PIVTOOLs" in res["error"]
    assert OLDER_RULES not in res["error"]


def test_the_current_rules_resaved_as_a_double_are_accepted(tree):
    _record_rules(tree, np.float64(TRANSFORM_RULES_VERSION))
    assert _click(tree, "flip_ud")["success"]


@pytest.mark.parametrize("value", [TRANSFORM_RULES_VERSION + 0.5, np.nan])
def test_a_rules_record_that_is_no_version_is_refused_as_damaged(tree, value):
    _record_rules(tree, np.float64(value))
    res = _click(tree, "flip_ud")
    assert not res["success"]
    assert "is not a whole number" in res["error"]
    assert OLDER_RULES not in res["error"]


def test_older_coordinates_are_refused_naming_the_frame_holding_the_transform(tree):
    _leave_mid_transform_by_older_rules(tree, frame=2)
    res = _click(tree, "flip_ud", frame=1)
    assert not res["success"]
    assert OLDER_RULES in res["error"]
    assert "B00002.mat" in res["error"]


# ---------------------------------------------------------------------------
# The frame worker: refusals by name, faults raised
# ---------------------------------------------------------------------------


def test_a_missing_frame_is_refused_naming_why(tree):
    path = _cam_dir(tree, 1) / (VECTOR_FORMAT % 1)
    path.unlink()

    outcome = TO.process_frame_worker(path, ["flip_ud"], True)

    assert outcome.refused.startswith("FileNotFoundError: ")
    assert outcome.already_transformed is False


# scipy raises no single error for a file that is not a .mat file: these contents
# give MatReadError and IndexError (scipy 1.16).
@pytest.mark.parametrize(
    "content, error",
    [(b"not a mat file", "MatReadError"), (b"this is not a mat file", "IndexError")],
)
def test_a_frame_that_is_no_mat_file_is_refused_naming_it(tree, content, error):
    path = _cam_dir(tree, 1) / (VECTOR_FORMAT % 1)
    path.write_bytes(content)

    outcome = TO.process_frame_worker(path, ["flip_ud"], True)

    assert outcome.refused is not None
    assert f"{path}: cannot be read as a .mat file ({error}: " in outcome.refused
    assert outcome.already_transformed is False


def test_a_fault_transforming_a_frame_is_raised_not_reported_as_a_refusal(
    tree, monkeypatch
):
    def _fault(runs, transformations):
        raise TypeError("a fault in the transform")

    monkeypatch.setattr(TO, "transform_result_runs", _fault)
    path = _cam_dir(tree, 1) / (VECTOR_FORMAT % 1)
    before = path.read_bytes()

    with pytest.raises(TypeError, match="a fault in the transform"):
        TO.process_frame_worker(path, ["flip_ud"], True)
    assert path.read_bytes() == before


def test_a_fault_transforming_a_tree_is_raised_not_reported_as_a_refusal(
    tree, monkeypatch
):
    """The command line's tree reports refusals (a file it cannot read or write, a
    refusal by name) as a failed tree; any other fault is raised with its
    traceback, and nothing is written."""

    def _fault(coords, run, transformation):
        raise TypeError("a fault in the coordinates")

    monkeypatch.setattr(TP, "apply_transformation_to_coordinates", _fault)
    before = _snapshot(tree)

    with pytest.raises(TypeError, match="a fault in the coordinates"):
        TransformProcessor(
            base_dir=tree, camera_transforms={1: ["flip_ud"]}
        ).process_camera(1)
    assert _snapshot(tree) == before
