"""POST /calibration/set_datum — the vector viewer's datum/offset coordinate rewrite.

Drives the REAL route handler against synthetic ``coordinates.mat`` files in a tmp
workspace; only ``get_config`` is mocked (base_paths + num_frame_pairs double). The
route was restored from the deleted v1 calibration package (commit 2f96833 removed it
while the GUI kept calling it), so these tests pin the v1 semantics: datum ``(x, y)``
subtracted first, then ``(x_offset, y_offset)`` added, all runs rewritten, stereo ``z``
untouched.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client

import pivtools_gui.calibration.app.views as V
from pivtools_core.config import CalibrationSourceError
from pivtools_core.coordinate_utils import (
    GRID_PERMUTATION_VARIABLE,
    GridPermutation,
    grid_permutation_record,
    read_grid_permutation,
)
from pivtools_core.run_manifest import UnfinishedRunError
from pivtools_gui.transforms.transform_operations import APPLIED_KEY

_NUM_FRAME_PAIRS = 10


class _FakeConfig:
    """A config with result folders and no calibration source."""

    calibration: dict = {}

    def __init__(self, base):
        self.base_paths = [str(base)]
        self.num_frame_pairs = _NUM_FRAME_PAIRS

    def get_calibration_source(self, idx):
        raise CalibrationSourceError("No calibration source set yet.")


def _write_coords(path, runs, with_z=False):
    """Write a coordinates.mat with one (x, y[, z]) grid pair per run."""
    fields = [("x", object), ("y", object)] + ([("z", object)] if with_z else [])
    struct = np.empty((len(runs),), dtype=fields)
    for i, (cx, cy) in enumerate(runs):
        struct["x"][i] = cx
        struct["y"][i] = cy
        if with_z:
            struct["z"][i] = np.full_like(cx, 3.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), {"coordinates": struct}, do_compression=True)


def _read_coords(path, run):
    mat = scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    coords = mat["coordinates"]
    el = (
        coords[run - 1]
        if (isinstance(coords, np.ndarray) and coords.dtype == object)
        else coords
    )
    return el


def _location(**overrides):
    """The location the viewer sends (useVectorViewer's locationOf): mono Cam1."""
    loc = {
        "camera": 1,
        "merged": False,
        "is_uncalibrated": False,
        "type_name": "instantaneous",
        "is_stereo": False,
    }
    loc.update(overrides)
    return loc


def _grid(x0=0.0, y0=0.0):
    x, y = np.meshgrid(np.arange(4, dtype=float) + x0, np.arange(3, dtype=float) + y0)
    return x, y


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    # Mounted as production mounts it, with the app's JSON error handlers.
    return backend_client(V.calibration_bp), tmp_path


def _inst_coords_path(base, cam=1, type_name="instantaneous"):
    return (
        base
        / "calibrated_piv"
        / str(_NUM_FRAME_PAIRS)
        / f"Cam{cam}"
        / type_name
        / "coordinates.mat"
    )


def test_offset_adds_to_all_runs_and_is_additive(env):
    client, base = env
    coords_path = _inst_coords_path(base)
    _write_coords(coords_path, [_grid(), _grid(100.0, 50.0)])

    body = {
        "base_path_idx": 0,
        "x_offset": 5.0,
        "y_offset": -2.0,
        **_location(),
    }
    r = client.post("/calibration/set_datum", json=body)
    assert r.status_code == 200 and r.get_json()["num_runs_updated"] == 2

    gx, gy = _grid()
    for run, (ex, ey) in enumerate([(gx, gy), (*_grid(100.0, 50.0),)], start=1):
        el = _read_coords(coords_path, run)
        np.testing.assert_allclose(np.asarray(el.x), ex + 5.0)
        np.testing.assert_allclose(np.asarray(el.y), ey - 2.0)

    # A second press adds again — offsets are additive, not absolute.
    r = client.post("/calibration/set_datum", json=body)
    assert r.status_code == 200
    el = _read_coords(coords_path, 1)
    np.testing.assert_allclose(np.asarray(el.x), gx + 10.0)
    np.testing.assert_allclose(np.asarray(el.y), gy - 4.0)


def test_datum_subtracts_then_offset_adds(env):
    client, base = env
    coords_path = _inst_coords_path(base)
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)])

    r = client.post(
        "/calibration/set_datum",
        json={
            "base_path_idx": 0,
            **_location(),
            "x": 2.0,
            "y": 1.0,
            "x_offset": 0.5,
            "y_offset": 0.0,
        },
    )
    assert r.status_code == 200
    el = _read_coords(coords_path, 1)
    np.testing.assert_allclose(np.asarray(el.x), gx - 2.0 + 0.5)
    np.testing.assert_allclose(np.asarray(el.y), gy - 1.0)


def test_stereo_z_preserved(env):
    client, base = env
    coords_path = (
        base
        / "stereo_calibrated"
        / str(_NUM_FRAME_PAIRS)
        / "Cam1_Cam2"
        / "instantaneous"
        / "coordinates.mat"
    )
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)], with_z=True)

    r = client.post(
        "/calibration/set_datum",
        json={
            "base_path_idx": 0,
            "x_offset": 3.0,
            "y_offset": 3.0,
            **_location(is_stereo=True, camera_pair=[1, 2]),
        },
    )
    assert r.status_code == 200
    el = _read_coords(coords_path, 1)
    np.testing.assert_allclose(np.asarray(el.x), gx + 3.0)
    np.testing.assert_allclose(np.asarray(el.z), np.full_like(gx, 3.5))


def test_merged_path_honored(env):
    client, base = env
    coords_path = (
        base
        / "calibrated_piv"
        / str(_NUM_FRAME_PAIRS)
        / "Merged"
        / "instantaneous"
        / "coordinates.mat"
    )
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)])

    r = client.post(
        "/calibration/set_datum",
        json={
            "base_path_idx": 0,
            "x_offset": 1.0,
            "y_offset": 0.0,
            **_location(merged=True),
        },
    )
    assert r.status_code == 200
    assert "Merged" in r.get_json()["coords_path"]
    el = _read_coords(coords_path, 1)
    np.testing.assert_allclose(np.asarray(el.x), gx + 1.0)


def test_missing_coordinates_is_404(env):
    client, _ = env
    r = client.post(
        "/calibration/set_datum",
        json={
            "base_path_idx": 0,
            **_location(type_name="ensemble"),
            "x_offset": 1.0,
        },
    )
    assert r.status_code == 404
    assert "Coordinates file not found" in r.get_json()["error"]


def test_explicit_base_path_wins_over_idx(env):
    client, base = env
    other = base / "elsewhere"
    coords_path = _inst_coords_path(other)
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)])

    r = client.post(
        "/calibration/set_datum",
        json={
            "base_path": str(other),
            "base_path_idx": 0,
            **_location(),
            "x_offset": 2.0,
            "y_offset": 0.0,
        },
    )
    assert r.status_code == 200
    el = _read_coords(coords_path, 1)
    np.testing.assert_allclose(np.asarray(el.x), gx + 2.0)


def test_a_base_path_index_the_config_does_not_list_is_refused_by_name(env):
    client, _ = env
    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 3, **_location(), "x_offset": 1.0},
    )
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == V.BASE_PATH_IDX_OUT_OF_RANGE.format(index=3, count=1)


def test_an_unfinished_run_is_refused_in_the_readers_words(env, monkeypatch):
    """A running or failed PIV run is the user's to finish: 400 with its sentence, and
    its coordinates are not rewritten."""
    client, base = env
    coords_path = _inst_coords_path(base)
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)])

    def _running(folder):
        raise UnfinishedRunError(f"the PIV run in {folder} is still running")

    monkeypatch.setattr(V, "require_finished_run", _running)
    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), "x_offset": 1.0},
    )
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert (
        answer["error"].startswith("the PIV run in ")
        and "still running" in (answer["error"])
    )
    np.testing.assert_allclose(np.asarray(_read_coords(coords_path, 1).x), gx)


@pytest.mark.parametrize("fault", [RuntimeError, ValueError])
def test_a_fault_in_the_rewrite_reaches_the_app_with_its_type_and_message(
    env, monkeypatch, fault
):
    """A fault no refusal names (here in the coordinate reader) is a server error that
    says what it was, never "Internal server error" and never a 400 blaming the
    request."""
    client, base = env
    _write_coords(_inst_coords_path(base), [_grid()])

    def _broken(coords, run):
        raise fault("a fault in the coordinate reader")

    monkeypatch.setattr(V, "extract_coordinates", _broken)
    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), "x_offset": 1.0},
    )
    answer = r.get_json()
    assert r.status_code == 500, answer
    assert answer["error"] == f"{fault.__name__}: a fault in the coordinate reader"


@pytest.mark.parametrize(
    "given, missing", [({"x": 2.0}, "y"), ({"y": 1.0}, "x")], ids=["x only", "y only"]
)
def test_a_datum_with_one_coordinate_is_refused_by_name(env, given, missing):
    """A datum is a point: one coordinate without the other is refused naming the
    missing one (400), never dropped while the offsets are applied, and the
    coordinates are not rewritten."""
    client, base = env
    coords_path = _inst_coords_path(base)
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy)])

    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), **given, "x_offset": 0.5},
    )

    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == V.DATUM_HALF_GIVEN.format(
        given="y" if missing == "x" else "x", missing=missing
    )
    np.testing.assert_allclose(np.asarray(_read_coords(coords_path, 1).x), gx)


def test_the_layout_record_of_a_calibrated_mono_run_is_kept(env):
    """A calibrated mono run records how its calibration laid out each pass; moving
    the datum changes positions, not the layout, so the record is written back as it
    was (statistics needs it to place the correlation-quality maps)."""
    client, base = env
    coords_path = _inst_coords_path(base)
    gx, gy = _grid()
    _write_coords(coords_path, [(gx, gy), (gx, gy)])
    turned = GridPermutation(transpose=True, flip_rows=True, flip_cols=False)
    mat = scipy.io.loadmat(str(coords_path))
    scipy.io.savemat(
        str(coords_path),
        {
            "coordinates": mat["coordinates"],
            GRID_PERMUTATION_VARIABLE: grid_permutation_record({1: turned}, 2),
        },
    )

    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), "x": 1.0, "y": 2.0},
    )

    assert r.status_code == 200, r.get_json()
    assert read_grid_permutation(coords_path) == {1: turned}
    np.testing.assert_allclose(np.asarray(_read_coords(coords_path, 2).x), gx - 1.0)


def test_a_file_without_a_layout_record_is_not_given_one(env):
    """Uncalibrated, merged and stereo coordinates carry no layout record: the rewrite
    leaves them without one."""
    client, base = env
    coords_path = _inst_coords_path(base)
    _write_coords(coords_path, [_grid()])

    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), "x_offset": 1.0},
    )

    assert r.status_code == 200, r.get_json()
    assert GRID_PERMUTATION_VARIABLE not in scipy.io.loadmat(str(coords_path))


def test_a_damaged_transform_record_is_refused_naming_the_file(env):
    """The list a transform recorded on the coordinates is written back as read, so
    one that is no list of transformations stops the rewrite, naming the file it is
    in."""
    client, base = env
    coords_path = _inst_coords_path(base)
    _write_coords(coords_path, [_grid()])
    mat = scipy.io.loadmat(str(coords_path))
    scipy.io.savemat(
        str(coords_path),
        {"coordinates": mat["coordinates"], APPLIED_KEY: np.array([1.0, 2.0])},
    )
    before = coords_path.read_bytes()

    r = client.post(
        "/calibration/set_datum",
        json={"base_path_idx": 0, **_location(), "x_offset": 1.0},
    )

    assert r.status_code == 500
    assert f"{coords_path}: {APPLIED_KEY} must be a list" in r.get_json()["error"]
    assert coords_path.read_bytes() == before
