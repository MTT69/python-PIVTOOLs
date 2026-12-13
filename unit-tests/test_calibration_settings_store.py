"""calibration_settings — the per-source settings sidecar store + record seeding.

The store replaces the YAML config as the home of pre-model calibration state:
these tests pin the contract (partial deep-merge saves, knob defaults written
from the template into every new file, required keys fail loudly, atomic write)
and the GUI seed that recovers a template from the model records on disk. The
schema checks are in test_calibration_settings_schema.py.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.calibration.settings_seed import seed_settings


def _source(tmp_path):
    src = tmp_path / "calib_src"
    src.mkdir()
    return src


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def test_root_for_source_directory_and_container(tmp_path):
    assert cs.root_for_source(tmp_path / "run1") == tmp_path / "run1" / "calibration"
    assert (
        cs.root_for_source(tmp_path / "images.set")
        == tmp_path / "calibration" / "images"
    )


def test_round_trip_with_knob_defaults(tmp_path):
    src = _source(tmp_path)
    cs.save_settings(
        src,
        {
            "image": {"image_format": "calib%05d.tif", "image_type": "standard"},
            "rig": {"dt": 0.004},
        },
    )
    loaded = cs.load_settings(src)
    assert loaded["image"]["image_format"] == "calib%05d.tif"
    assert loaded["rig"]["dt"] == 0.004
    # knob defaults are written from the template into the new file
    assert loaded["methods"]["charuco"]["min_corners"] == 6
    assert loaded["rig"]["interpolator"] == "lanczos"
    assert loaded["schema_version"] == cs.SCHEMA_VERSION


def test_partial_save_preserves_other_blocks(tmp_path):
    src = _source(tmp_path)
    board = cs.board_templates()["custom_dot"]
    board["pitch_mm"] = 12.5
    cs.save_settings(
        src,
        {
            "image": {"image_format": "a%03d.png", "image_type": "standard"},
            "board": board,
        },
    )
    cs.save_settings(src, {"methods": {"charuco": {"min_corners": 11}}})
    loaded = cs.load_settings(src)
    assert loaded["board"] == board
    assert loaded["methods"]["charuco"]["min_corners"] == 11
    assert loaded["image"]["image_format"] == "a%03d.png"


def test_lists_replace_wholesale(tmp_path):
    src = _source(tmp_path)
    cs.save_settings(
        src,
        {
            "image": {
                "image_format": "a%03d.png",
                "image_type": "standard",
                "camera_subfolders": ["c1", "c2"],
            }
        },
    )
    cs.save_settings(src, {"image": {"camera_subfolders": ["only"]}})
    assert cs.load_settings(src)["image"]["camera_subfolders"] == ["only"]


def test_missing_file_raises_actionable(tmp_path):
    src = _source(tmp_path)
    with pytest.raises(FileNotFoundError) as e:
        cs.load_settings(src)
    assert "init-settings" in str(e.value)
    assert str(src) in str(e.value)
    assert cs.try_load_settings(src) is None


def test_a_file_source_has_no_settings_file_on_every_os(tmp_path):
    """A settings.yaml below a plain file cannot exist: absent, as on Windows.

    POSIX opens ``image.im7/calibration/settings.yaml`` with ENOTDIR, Windows with
    ENOENT; both mean the file is not there.
    """
    image = tmp_path / "B00003.im7"
    image.touch()
    assert cs.read_stored_settings(image) is None
    with pytest.raises(cs.CalibrationSettingsMissing):
        cs.load_settings(image)


def test_missing_required_image_keys_raise(tmp_path):
    src = _source(tmp_path)
    cs.save_settings(src, {})  # template: required keys still None
    with pytest.raises(ValueError) as e:
        cs.load_settings(src)
    assert "image.image_format" in str(e.value)
    # try_load_settings must NOT swallow a present-but-invalid file
    with pytest.raises(ValueError):
        cs.try_load_settings(src)


def test_schema_version_mismatch_raises(tmp_path):
    src = _source(tmp_path)
    path = cs.settings_path(src)
    path.parent.mkdir(parents=True)
    path.write_text(
        yaml.dump(
            {
                "schema_version": 99,
                "image": {"image_format": "a%03d.png", "image_type": "standard"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as e:
        cs.load_settings(src)
    assert "schema_version" in str(e.value)


def test_reload_after_external_edit(tmp_path):
    """The mtime cache must not serve stale values after the file changes."""
    src = _source(tmp_path)
    cs.save_settings(
        src, {"image": {"image_format": "a%03d.png", "image_type": "standard"}}
    )
    assert cs.load_settings(src)["rig"]["dt"] is None
    cs.save_settings(src, {"rig": {"dt": 0.01}})
    assert cs.load_settings(src)["rig"]["dt"] == 0.01


def test_no_tmp_file_left_behind(tmp_path):
    src = _source(tmp_path)
    cs.save_settings(
        src, {"image": {"image_format": "a%03d.png", "image_type": "standard"}}
    )
    assert sorted(os.listdir(cs.root_for_source(src))) == [cs.SETTINGS_FILENAME]


# Two processes saving the same sidecar at once, as the GUI and a CLI apply can.
# Each save is a few milliseconds, so this many overlap many times over.
SAVES_PER_PROCESS = 60

_SAVE_LOOP = """
import sys
from pivtools_core import calibration_settings as cs
for i in range(int(sys.argv[2])):
    cs.save_settings(sys.argv[1], {"rig": {"dt": float(i + 1)}})
"""


def test_two_processes_saving_one_sidecar_do_not_collide(tmp_path):
    """Each writer stages its own temp file, so neither consumes the other's."""
    src = _source(tmp_path)
    cs.save_settings(
        src, {"image": {"image_format": "a%03d.png", "image_type": "standard"}}
    )
    repo_root = Path(__file__).resolve().parents[1]
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", _SAVE_LOOP, str(src), str(SAVES_PER_PROCESS)],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    outcomes = [(w.wait(timeout=120), w.stderr.read()) for w in writers]
    for writer in writers:
        writer.stdout.close()
        writer.stderr.close()

    assert [code for code, _ in outcomes] == [0, 0], [err for _, err in outcomes]
    assert sorted(os.listdir(cs.root_for_source(src))) == [cs.SETTINGS_FILENAME]
    stored = yaml.safe_load(cs.settings_path(src).read_text(encoding="utf-8"))
    assert stored["rig"]["dt"] == float(SAVES_PER_PROCESS)


# ---------------------------------------------------------------------------
# Seed from records
# ---------------------------------------------------------------------------


def test_seed_defaults_when_no_records(tmp_path):
    src = _source(tmp_path)
    seeded = seed_settings(src)
    # visible starting guesses for the GUI form
    assert seeded["image"]["image_format"] == "calib%05d.tif"
    assert seeded["image"]["image_type"] == "standard"
    assert seeded["rig"]["dt"] is None


def test_seed_recovers_board_meta_from_mono_record(tmp_path):
    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=2,
        origin_px=(0.0, 0.0),
        px_per_mm=10.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
    )
    record.board_meta = {
        "geometry": {
            "board_type": "dotboard",
            "dot_spacing_mm": 12.5,
            "model_type": "pinhole",
            "datum_frame": 3,
        },
        "dt": 0.004,
        "n_views": 24,
    }
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 2, "dotboard"))
    seeded = seed_settings(src)
    assert seeded["board"]["kind"] == "custom_dot"
    assert seeded["board"]["pitch_mm"] == 12.5
    assert seeded["board"]["stepped"] is False
    assert seeded["methods"]["planar"]["model_type"] == "pinhole"
    assert seeded["rig"]["dt"] == 0.004
    assert seeded["rig"]["datum_frame"] == 3
    assert seeded["image"]["n_views"] == 24
    assert seeded["rig"]["camera"] == 2


def test_seed_recovers_a_charuco_board_from_its_record(tmp_path):
    """The record stamps metres as square_size_m; the board block holds square_size."""
    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=10.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
    )
    record.board_meta = {
        "geometry": {
            "board_type": "charuco",
            "squares_h": 10,
            "squares_v": 7,
            "square_size_m": 0.03,
            "marker_ratio": 0.75,
            "aruco_dict": "DICT_5X5_100",
            "min_corners": 8,
        }
    }
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "charuco"))
    seeded = seed_settings(src)
    assert seeded["board"] == {
        "kind": "charuco",
        "squares_h": 10,
        "squares_v": 7,
        "square_size": 0.03,
        "marker_ratio": 0.75,
        "aruco_dict": "DICT_5X5_100",
    }
    assert seeded["methods"]["charuco"]["min_corners"] == 8
    assert cs.validate_settings(seeded) == []


def test_seed_scale_factor_px_per_mm(tmp_path):
    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=13.65,
        dt=0.0057,
        x_dir="right",
        y_dir="up",
    )
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "scale_factor"))
    seeded = seed_settings(src)
    assert seeded["methods"]["scale_factor"]["px_per_mm"] == pytest.approx(13.65)
    assert seeded["rig"]["dt"] == pytest.approx(0.0057)


@pytest.mark.parametrize("x_dir, y_dir", [("left", "down"), ("up", "left")])
def test_seed_scale_factor_axes_from_the_model(tmp_path, x_dir, y_dir):
    """After a Reset the form shows the image directions the saved model maps, not the
    template's right/up."""
    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=13.65,
        dt=0.0057,
        x_dir=x_dir,
        y_dir=y_dir,
    )
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "scale_factor"))
    block = seed_settings(src)["methods"]["scale_factor"]
    assert (block["x_dir"], block["y_dir"]) == (x_dir, y_dir)


def test_seed_camera_pair_from_stereo_dir_even_if_record_unreadable(tmp_path):
    src = _source(tmp_path)
    model_dir = cs.root_for_source(src) / "stereo_charuco_cam2_cam3" / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "stereo_model_pinhole.mat").write_bytes(b"not a mat file")
    seeded = seed_settings(src)
    assert seeded["rig"]["camera_pair"] == [2, 3]


def test_seed_shared_rig_keys_come_from_newest_record(tmp_path):
    """Regression: dt/datum_frame/n_views were applied per-record, so board
    insertion order (not record age) picked the winner. The rig keys must come
    from the single newest record; per-board geometry stays per-board."""
    import os
    import time

    src = _source(tmp_path)

    def _make(camera, board, dt):
        record = build_scale_factor_record(
            camera=camera,
            origin_px=(0.0, 0.0),
            px_per_mm=10.0,
            dt=dt,
            x_dir="right",
            y_dir="up",
        )
        record.board_meta["geometry"] = {"board_type": board}
        model_dir = REC.mono_model_dir_for_source(src, camera, board)
        REC.save_mono(record, model_dir)
        return next(model_dir.glob("model_*.mat"))

    now = time.time()
    # Cam1/dotboard is globbed FIRST (insertion order) but is the NEWER record;
    # Cam2/scale_factor is applied last but is a day old. Last-write-wins would
    # seed the stale 0.002.
    newer = _make(1, "dotboard", dt=0.001)
    older = _make(2, "scale_factor", dt=0.002)
    os.utime(newer, (now, now))
    os.utime(older, (now - 86400, now - 86400))

    seeded = seed_settings(src)
    assert seeded["rig"]["dt"] == pytest.approx(0.001)


def test_scale_factor_use_images_default_and_round_trip(tmp_path):
    """The Scale Factor tab's "Use calibration images" toggle persists per source:
    templated True, and an explicit False survives a save of another block."""
    src = _source(tmp_path)
    cs.save_settings(
        src, {"image": {"image_format": "a%03d.tif", "image_type": "standard"}}
    )
    assert cs.load_settings(src)["methods"]["scale_factor"]["use_images"] is True
    cs.save_settings(src, {"methods": {"scale_factor": {"use_images": False}}})
    cs.save_settings(src, {"methods": {"scale_factor": {"px_per_mm": 12.0}}})
    sf = cs.load_settings(src)["methods"]["scale_factor"]
    assert sf["use_images"] is False
    assert sf["px_per_mm"] == 12.0
    fresh = tmp_path / "fresh_src"
    fresh.mkdir()
    assert seed_settings(fresh)["methods"]["scale_factor"]["use_images"] is True
