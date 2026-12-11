"""YAML calibration block = pointer only — read-time refusal + generate dt contract.

config.yaml holds only the calibration pointer (calibration_sources, source,
source_idx, active); everything else lives in the per-source settings sidecar.
These tests pin that a config still carrying a pre-sidecar calibration key, or
no calibration section at all, is refused when it is read, the generate-time dt
resolution on both the route and CLI paths (request/--dt > sidecar rig.dt > loud
error, never a default), and the stereo self-cal leg of the apply z/tilt precedence
(``StereoRecord.sc_*`` returns the stored self-cal, 0.0 when absent — the
request-override leg is a plain ``if key in request`` branch in the route/CLI).

Usage:
    pytest unit-tests/test_calibration_pointer_config.py -v
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
from fixtures.calibration_boards import charuco_board
from fixtures.configs import (
    Whole,
    make_refused_test_config,
    make_test_config,
)
from fixtures.refusals import issues_at_read, write_without

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pivtools_core.calibration_settings as cs
from pivtools_cli.calibration_cli import _generate_dt_cli
from pivtools_core.config import (
    CALIBRATION_SOURCE_OUT_OF_RANGE,
    CalibrationSourceError,
    Config,
)
from pivtools_core.config_schema import template_document
from pivtools_gui.calibration.app.views import _generate_dt
from pivtools_gui.calibration.record import StereoRecord, WorldFrame
from pivtools_gui.calibration.runio import DT_NOT_SET

# The source and output folders the config points at; nothing here reads them.
_PATHS = {"base_paths": ["/tmp/results"], "source_paths": ["/tmp/source"]}


def _write_yaml(directory: Path, calibration: dict) -> Path:
    """The template config.yaml in ``directory`` with ``calibration`` merged into
    its calibration block."""
    return make_test_config(directory, {"paths": _PATHS, "calibration": calibration})


_STALE_KEYS = {
    # pre-sidecar keys — each refused at read
    "image_format": "calib%05d.tif",
    "image_type": "standard",
    "n_views": 10,
    "dt": 0.004,
    "piv_type": "instantaneous",
    "dotboard": {"dot_spacing_mm": 15.0, "model_type": "pinhole"},
    "global_coordinates": {"enabled": True, "datum_pixel": [1.0, 2.0]},
}


# ---------------------------------------------------------------------------
# The calibration block is read as a pointer only
# ---------------------------------------------------------------------------


def test_stale_calibration_keys_are_refused_at_read(tmp_path):
    """Each pre-sidecar key is its own issue, pointing at the settings sidecar."""
    path = make_refused_test_config(
        tmp_path,
        {
            "paths": _PATHS,
            "calibration": {
                "calibration_sources": ["/data/calib_a", "/data/calib_b"],
                "source": "",
                "source_idx": 1,
                "active": "planar",
            },
        },
        # Whole: a stale key whose value is a mapping (``dotboard``) is refused as
        # one unknown key, not key by key.
        {"calibration": {key: Whole(value) for key, value in _STALE_KEYS.items()}},
    )
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == [
        f"calibration.{key}" for key in _STALE_KEYS
    ]
    assert all("settings.yaml" in issue.hint for issue in issues)


def test_calibration_source_path_is_stripped(tmp_path):
    """A pasted path with stray whitespace resolves to the clean path.

    A leading space in the GUI source field once reached
    ``save_settings`` as ``' C:\...\calibration'`` and ``mkdir`` raised
    WinError 123 (a name starting with a space) on every settings autosave.
    """
    yaml_path = _write_yaml(
        tmp_path,
        {"calibration_sources": ["  /data/calib_a 	"], "active": "planar"},
    )
    cfg = Config(path=str(yaml_path))
    assert cfg.calibration_sources == [Path("/data/calib_a")]
    assert cfg.get_calibration_source(0) == Path("/data/calib_a")


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_blank_calibration_source_is_rejected(tmp_path, blank):
    """A blank entry must raise, never resolve to ``Path('')`` — the process cwd.

    The GUI saves the source field as typed, so a cleared field reaches config as
    ``['']``. Resolving that to ``.`` would let a generate route write its model
    under the server's working directory and report success.
    """
    yaml_path = _write_yaml(
        tmp_path,
        {"calibration_sources": ["/data/calib_a", blank], "active": "planar"},
    )
    cfg = Config(path=str(yaml_path))
    assert cfg.get_calibration_source(0) == Path("/data/calib_a")
    with pytest.raises(ValueError, match=r"Calibration source 2 is empty"):
        cfg.get_calibration_source(1)


_SOURCE_PURPOSE = (
    "It is the folder that holds the calibration images and where calibration "
    "models are saved (a scale factor without images needs only the folder)."
)


def test_unset_calibration_source_explains_the_folder(tmp_path):
    # The template's empty calibration_sources is the unset state.
    yaml_path = _write_yaml(tmp_path, {"active": "scale_factor"})
    cfg = Config(path=str(yaml_path))
    with pytest.raises(ValueError) as exc:
        cfg.get_calibration_source(0)
    assert str(exc.value) == (
        f"No calibration source set yet. {_SOURCE_PURPOSE} "
        "(calibration.calibration_sources in config.yaml)"
    )


def test_blank_calibration_source_explains_the_folder(tmp_path):
    yaml_path = _write_yaml(
        tmp_path, {"calibration_sources": [""], "active": "scale_factor"}
    )
    cfg = Config(path=str(yaml_path))
    with pytest.raises(ValueError) as exc:
        cfg.get_calibration_source(0)
    assert str(exc.value) == (f"Calibration source 1 is empty. {_SOURCE_PURPOSE}")


def test_template_image_format_is_tif():
    """A fresh config's image pattern is .tif (B%05d_A.tif), not .tiff."""
    formats = template_document()["images"]["image_format"]
    assert formats and all(f.endswith(".tif") for f in formats)


@pytest.mark.parametrize("value", [None, []], ids=["null", "empty list"])
def test_a_blank_image_format_is_refused_at_read(tmp_path, value):
    path = make_refused_test_config(
        tmp_path, {"paths": _PATHS}, {"images": {"image_format": value}}
    )
    assert [issue.path for issue in issues_at_read(path)] == ["images.image_format"]


def test_config_without_calibration_block_is_refused_at_read(tmp_path):
    issues = issues_at_read(write_without(tmp_path, ["calibration"], {"paths": _PATHS}))
    assert [issue.path for issue in issues] == ["calibration"]


# ---------------------------------------------------------------------------
# Generate-time dt: request/--dt > sidecar rig.dt > loud error
# ---------------------------------------------------------------------------


_VALID_IMAGE = {"image_format": "calib%05d.tif", "image_type": "standard"}


def _source_with_dt(tmp_path, dt):
    source = tmp_path / "calib"
    # image block must be valid — load_settings fail-louds on a null image_format
    cs.save_settings(source, {"image": dict(_VALID_IMAGE), "rig": {"dt": dt}})
    return source


def test_generate_dt_request_wins_over_sidecar(tmp_path):
    source = _source_with_dt(tmp_path, 0.25)
    assert _generate_dt({"dt": 0.5}.get, source) == 0.5


def test_generate_dt_falls_to_sidecar(tmp_path):
    source = _source_with_dt(tmp_path, 0.25)
    assert _generate_dt({}.get, source) == 0.25


def test_generate_dt_empty_string_is_unset(tmp_path):
    """The GUI sends '' while the field is being edited — not a value."""
    source = _source_with_dt(tmp_path, 0.25)
    assert _generate_dt({"dt": ""}.get, source) == 0.25


def test_generate_dt_raises_when_nowhere(tmp_path):
    unseeded = tmp_path / "no_sidecar"
    with pytest.raises(ValueError) as refused:
        _generate_dt({}.get, unseeded)
    assert str(refused.value) == DT_NOT_SET

    seeded_null = tmp_path / "seeded"
    # valid image block, template rig.dt stays null
    cs.save_settings(seeded_null, {"image": dict(_VALID_IMAGE)})
    with pytest.raises(ValueError) as refused:
        _generate_dt({}.get, seeded_null)
    assert str(refused.value) == DT_NOT_SET


def test_generate_dt_cli_flag_wins_then_sidecar_then_exit(tmp_path):
    source = _source_with_dt(tmp_path, 0.25)
    assert _generate_dt_cli(argparse.Namespace(dt=2.0), source) == 2.0
    assert _generate_dt_cli(argparse.Namespace(dt=None), source) == 0.25
    with pytest.raises(SystemExit) as refused:
        _generate_dt_cli(argparse.Namespace(dt=None), tmp_path / "no_sidecar")
    assert str(refused.value) == f"calibration: {DT_NOT_SET}"


def test_a_missing_dt_is_one_sentence_naming_the_gui_field_and_the_cli_flag():
    """The GUI and the command line answer a missing dt alike, naming where each sets it."""
    assert "Δt (seconds)" in DT_NOT_SET and "--dt" in DT_NOT_SET
    assert "\u2014" not in DT_NOT_SET and "request" not in DT_NOT_SET


def test_detect_stereo_reads_geometry_from_sidecar(tmp_path, monkeypatch):
    """Regression: detect-stereo built its board params from the pointer-only YAML
    block instead of the settings sidecar, so sidecar geometry never reached the
    detector. Drive the command up to the detector build and assert the sidecar
    board's geometry arrived."""
    import pivtools_cli.calibration_cli as cc

    source = tmp_path / "calib"
    cs.save_settings(
        source,
        {
            "image": {**_VALID_IMAGE, "n_views": 3},
            "rig": {"dt": 1.0, "camera_pair": [1, 2]},
            "board": charuco_board(squares_h=12, squares_v=9, square_size=0.04),
        },
    )

    class _Stop(Exception):
        pass

    captured = {}

    def _capture_build(board, params):
        captured["board"], captured["params"] = board, params
        raise _Stop  # geometry resolved — stop before any image I/O

    monkeypatch.setattr(cc, "build_detector", _capture_build)
    monkeypatch.setattr(
        cc, "get_config", lambda: argparse.Namespace(calibration={"active": "planar"})
    )

    args = argparse.Namespace(
        source=str(source),
        camera_pair=None,
        image_format=None,
        n_views=None,
        distortion=None,
        world_frame=None,
        dt=None,
    )
    with pytest.raises(_Stop):
        cc.detect_stereo_command(args)

    assert captured["board"] == "charuco"
    assert captured["params"].squares_h == 12
    assert captured["params"].squares_v == 9
    assert captured["params"].square_size_m == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# Stereo apply z/tilt: the self-cal leg (request leg is a request-key branch)
# ---------------------------------------------------------------------------


def test_settings_post_persists_seed_before_partial(tmp_path):
    """Regression: the first POST for a source started from the defaults
    template, discarding the record-recovered seed shown by GET. The route now
    persists the seed as the base, then merges the client partial over it."""
    from flask import Flask

    import pivtools_gui.calibration.app.views as V
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.pipeline import build_scale_factor_record

    source = tmp_path / "calib"
    source.mkdir()
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=13.65,
        dt=0.0057,
        x_dir="right",
        y_dir="up",
    )
    REC.save_mono(record, REC.mono_model_dir_for_source(source, 1, "scale_factor"))

    class _Cfg:
        calibration = {"source_idx": 0}
        camera_count = 2  # the settings POST prunes camera_subfolders to it

        def get_calibration_source(self, idx):
            return source

    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    client = app.test_client()
    import unittest.mock as mock

    with mock.patch.object(V, "get_config", lambda: _Cfg()):
        r = client.post(
            "/calibration/settings",
            json={"source_path_idx": 0, "settings": {"rig": {"camera": 2}}},
        )
    assert r.status_code == 200

    stored = cs.load_settings(source)
    assert stored["rig"]["camera"] == 2  # the client partial won its key
    # ...but the record-recovered seed survived underneath it
    assert stored["rig"]["dt"] == pytest.approx(0.0057)
    assert stored["methods"]["scale_factor"]["px_per_mm"] == pytest.approx(13.65)


def test_stereo_record_self_cal_is_zero_only_without_a_block():
    """No self-calibration (an empty block) applies no correction; a block that lacks
    part of the applied sheet is stale and refused, never read as zero."""
    # model/R/T payloads are irrelevant to the sc_* properties under test
    rec = StereoRecord(
        world_frame=WorldFrame(mode="image"),
        cam1=1,
        cam2=2,
        board_type="dotboard",
        model1=None,
        model2=None,
        R_stereo=None,
        T_stereo=None,
    )
    assert rec.sc_z_offset == 0.0
    assert rec.sc_tilt_x == 0.0
    assert rec.sc_tilt_y == 0.0

    rec.self_cal = {"z_offset": 1.5, "tilt_x": 0.01, "tilt_y": 0.0}
    assert rec.sc_z_offset == 1.5
    assert rec.sc_tilt_x == 0.01
    assert rec.sc_tilt_y == 0.0

    rec.self_cal = {"z_offset": 1.5, "tilt_x": 0.01}
    with pytest.raises(ValueError, match="lacks tilt_y"):
        rec.sc_tilt_y


@pytest.mark.parametrize("idx", [2, 5, -1])
def test_a_calibration_source_index_past_the_list_is_a_source_error(tmp_path, idx):
    """An index the list does not hold is the user's configuration to fix, answered as
    a calibration source error (a negative index never counts from the end)."""
    yaml_path = _write_yaml(
        tmp_path,
        {"calibration_sources": ["/data/a", "/data/b"], "active": "planar"},
    )
    cfg = Config(path=str(yaml_path))
    with pytest.raises(CalibrationSourceError) as exc:
        cfg.get_calibration_source(idx)
    assert str(exc.value) == CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=idx, count=2)
