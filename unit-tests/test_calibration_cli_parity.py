"""Calibration CLI parity with the GUI routes.

- (a) the CLI never reuses an existing model: every detect re-solves, as the GUI does.
- (b) the fit knobs come from ONE reader, ``calibration_settings.fit_knobs``, with
  ``use_release_object`` defaulting False for mono and stereo alike (GUI parity).
- (c) ``apply-calibration`` with the stereo method runs the stereo apply.
- (d) ``calibration.source`` is not read: ``calibration_sources[source_idx]`` only.
- (e) ``_load_clicks`` keeps ``origin_mm``.
- (f) the joint detections sidecar: OSError warns (persist skipped), ValueError raises.
- (g) zero planned apply units exit with "no datasets/cameras configured".
- (h) ``--camera`` with ``--all-paths`` is refused.
- (i) ``detect-stereo --model-type`` other than pinhole is refused.
- (j) dead helpers are gone.
- 9   ``main`` reports ValueError / FileNotFoundError / InputsCorrupt as one line and
  exit 1; the traceback only under ``--debug`` / ``PIVTOOLS_DEBUG=1``.
- ``main`` writes UTF-8 to a pipe or redirect, so a refusal holding Δt reaches a
  log file as Δt whatever the console's code page.

Usage:
    pytest unit-tests/test_calibration_cli_parity.py -v
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from fixtures.calibration_boards import charuco_board, dot_board

import pivtools_cli.calibration_cli as cli
from pivtools_cli import cli as top_cli
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration.inputs_store import InputsCorrupt


class _Stop(Exception):
    """Raised by a stub to end a command once the behaviour under test is seen."""


class _FakeConfig:
    """The Config surface the calibration CLI commands read."""

    def __init__(self, source: Path, active: str = "planar", camera_count: int = 2):
        self._source = source
        self.calibration = {
            "calibration_sources": [str(source)],
            "source_idx": 0,
            "active": active,
        }
        self.camera_count = camera_count
        self.camera_numbers = list(range(1, camera_count + 1))
        self.vector_format = ["%05d.mat"]

    def get_calibration_source(self, idx: int) -> Path:
        assert idx == 0
        return self._source


def _charuco_source(tmp_path: Path) -> Path:
    src = tmp_path / "calib"
    src.mkdir()
    cs.save_settings(
        src,
        {
            "image": {
                "image_format": "c%05d.tif",
                "image_type": "standard",
                "n_views": 2,
            },
            "rig": {"dt": 1e-3},
            "board": charuco_board(),
        },
    )
    return src


@pytest.fixture
def source(tmp_path, monkeypatch):
    src = _charuco_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    return src


def _detect_args(**over) -> SimpleNamespace:
    base = dict(
        source=None,
        camera=None,
        camera_pair=None,
        image_format=None,
        n_views=None,
        distortion=None,
        model_type=None,
        no_figures=True,
        force=False,
        dt=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _stub_loading(monkeypatch):
    """No image I/O and no real detection: the solve's inputs are not under test."""
    monkeypatch.setattr(
        cli, "_load_views", lambda *a, **k: [np.zeros((8, 8), np.uint8)] * 2
    )

    class _Det:
        def detect(self, _img):
            return SimpleNamespace(success=False)

    monkeypatch.setattr(cli, "build_detector", lambda board, params: _Det())
    monkeypatch.setattr(
        cli,
        "detect_set",
        lambda board, params, images, names, on_view=None: [
            _Det().detect(i) for i in images
        ],
    )


# ---------------------------------------------------------------------------
# (a) always re-solve
# ---------------------------------------------------------------------------


def test_detect_mono_resolves_even_when_a_model_exists(source, monkeypatch):
    _stub_loading(monkeypatch)
    monkeypatch.setattr(
        cli.rec, "resolve_mono_path", lambda *a, **k: source / "existing.mat"
    )

    class _Cal:
        def __init__(self, **kwargs):
            raise _Stop(kwargs)

    monkeypatch.setattr(cli, "Calibrator", _Cal)
    with pytest.raises(_Stop):
        cli.detect_mono_command(_detect_args(camera=1))


def test_detect_stereo_resolves_even_when_a_model_exists(source, monkeypatch):
    _stub_loading(monkeypatch)
    monkeypatch.setattr(
        cli.rec, "resolve_stereo_path", lambda *a, **k: source / "existing.mat"
    )

    class _Cal:
        def __init__(self, **kwargs):
            raise _Stop(kwargs)

    monkeypatch.setattr(cli, "StereoCalibrator", _Cal)
    with pytest.raises(_Stop):
        cli.detect_stereo_command(_detect_args())


def test_reuse_helpers_removed():
    assert not hasattr(cli, "_existing_mono_path")
    assert not hasattr(cli, "_reusable_stereo")


# ---------------------------------------------------------------------------
# (b) one fit-knob reader, use_release_object False by default
# ---------------------------------------------------------------------------


def test_fit_knobs_defaults():
    knobs = cs.fit_knobs(cs.default_settings())
    assert knobs == {
        "distortion_model": "standard",
        "fix_aspect_ratio": True,
        "few_view_fix_k2": True,
        "use_release_object": False,
    }


def test_fit_knobs_reads_the_fit_block():
    settings = cs.default_settings()
    settings["fit"].update(
        distortion_model="rational", fix_aspect_ratio=False, use_release_object=True
    )
    assert cs.fit_knobs(settings) == {
        "distortion_model": "rational",
        "fix_aspect_ratio": False,
        "few_view_fix_k2": True,
        "use_release_object": True,
    }


@pytest.mark.parametrize(
    "command, cal_attr",
    [
        ("detect_mono_command", "Calibrator"),
        ("detect_stereo_command", "StereoCalibrator"),
    ],
)
def test_cli_use_release_object_defaults_false(source, monkeypatch, command, cal_attr):
    """Stereo used to default True on the CLI while the GUI route defaults False."""
    _stub_loading(monkeypatch)
    seen = {}

    class _Cal:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            raise _Stop

    monkeypatch.setattr(cli, cal_attr, _Cal)
    with pytest.raises(_Stop):
        getattr(cli, command)(_detect_args(camera=1))
    assert seen["use_release_object"] is False
    # The stored fix_k2 goes to the fit uncounted; the fit applies it to its views.
    assert seen["few_view_fix_k2"] is True
    assert seen["fix_aspect_ratio"] is True
    assert seen["distortion_model"].value == "standard"


def test_cli_distortion_flag_overrides_sidecar(source, monkeypatch):
    _stub_loading(monkeypatch)
    seen = {}

    class _Cal:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            raise _Stop

    monkeypatch.setattr(cli, "Calibrator", _Cal)
    with pytest.raises(_Stop):
        cli.detect_mono_command(_detect_args(camera=1, distortion="rational"))
    assert seen["distortion_model"].value == "rational"


# ---------------------------------------------------------------------------
# (c) apply-calibration honours the stereo method
# ---------------------------------------------------------------------------


def _apply_args(**over) -> SimpleNamespace:
    base = dict(
        method=None,
        source=None,
        camera=None,
        dt=None,
        z_world=None,
        tilt_x=None,
        tilt_y=None,
        uncalibrated_dir=None,
        calibrated_dir=None,
        all_paths=True,
        type_name=None,
        model_type=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_apply_calibration_dispatches_stereo_active(tmp_path, monkeypatch):
    src = _charuco_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src, active="stereo"))
    seen = {}

    def _stereo(args, *, command):
        seen["args"] = args
        seen["command"] = command
        return 7

    monkeypatch.setattr(cli, "apply_stereo_command", _stereo)
    assert cli.apply_calibration_command(_apply_args()) == 7
    assert seen["command"] == "apply-calibration"
    stereo_args = seen["args"]
    assert not hasattr(stereo_args, "board")
    assert stereo_args.all_paths is True
    assert stereo_args.camera_pair is None
    assert stereo_args.interpolator is None


def test_apply_calibration_stereo_active_refuses_explicit_mono_dirs(
    tmp_path, monkeypatch
):
    src = _charuco_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src, active="stereo"))
    with pytest.raises(SystemExit, match="apply-stereo"):
        cli.apply_calibration_command(
            _apply_args(all_paths=False, uncalibrated_dir="u", calibrated_dir="c")
        )


def test_apply_calibration_explicit_method_stays_mono(tmp_path, monkeypatch):
    """--method planar names a mono apply while calibration.active is stereo."""
    src = _charuco_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src, active="stereo"))
    monkeypatch.setattr(
        cli, "apply_stereo_command", lambda a: pytest.fail("dispatched to stereo")
    )

    def _plan(*a, **k):
        assert a[3] is False  # stereo flag passed to the planner
        raise _Stop

    monkeypatch.setattr(cli.runio, "plan_apply_units", _plan)
    with pytest.raises(_Stop):
        cli.apply_calibration_command(_apply_args(method="planar"))


# ---------------------------------------------------------------------------
# (d) calibration.source is not read
# ---------------------------------------------------------------------------


def test_source_ignores_calibration_source_key(tmp_path, monkeypatch):
    src = _charuco_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    cfg = {"source": str(tmp_path / "elsewhere"), "source_idx": 0}
    assert cli._source(cfg) == src
    assert cli._source(cfg, override=str(tmp_path / "flag")) == tmp_path / "flag"


# ---------------------------------------------------------------------------
# (f) joint detections sidecar persistence
# ---------------------------------------------------------------------------


def _persist(monkeypatch, exc):
    def _boom(*a, **k):
        raise exc

    monkeypatch.setattr(cli, "save_inputs", _boom)
    return cli._persist_joint_detections(
        Path("/nowhere"),
        board="charuco",
        detections={},
        image_size_by_cam={},
        det_key="k",
        board_params={},
        replace_unreadable=False,
    )


def test_joint_persist_oserror_warns(monkeypatch, capsys):
    skipped = _persist(monkeypatch, OSError("read-only volume"))
    assert skipped == "sidecar not written: read-only volume"
    assert "sidecar not written: read-only volume" in capsys.readouterr().out


def test_joint_persist_valueerror_raises(monkeypatch):
    with pytest.raises(ValueError, match="bad shape"):
        _persist(monkeypatch, ValueError("bad shape"))


def test_joint_persist_success_returns_none(monkeypatch):
    monkeypatch.setattr(cli, "save_inputs", lambda *a, **k: None)
    assert (
        cli._persist_joint_detections(
            Path("/nowhere"),
            board="charuco",
            detections={},
            image_size_by_cam={},
            det_key="k",
            board_params={},
            replace_unreadable=False,
        )
        is None
    )


# ---------------------------------------------------------------------------
# (g) zero planned units, (h) --camera with --all-paths
# ---------------------------------------------------------------------------


def test_apply_calibration_zero_units_exits(source, monkeypatch):
    monkeypatch.setattr(cli.runio, "plan_apply_units", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="no datasets/cameras configured"):
        cli.apply_calibration_command(_apply_args())


def test_apply_stereo_zero_units_exits(source, monkeypatch):
    monkeypatch.setattr(cli.runio, "plan_apply_units", lambda *a, **k: [])
    args = _apply_args(
        camera_pair=None,
        interpolator=None,
        uncalibrated_dir_cam1=None,
        uncalibrated_dir_cam2=None,
    )
    with pytest.raises(SystemExit, match="no datasets/cameras configured"):
        cli.apply_stereo_command(args)


def _units_the_second_without_dt(monkeypatch, **paths) -> list:
    """Two planned units: the first's model records dt, the second's (made by an older
    PIVTOOLs) does not."""
    units = [
        {
            "record": SimpleNamespace(
                sc_z_offset=0.0, sc_tilt_x=0.0, sc_tilt_y=0.0, board_meta=meta
            ),
            "out": Path(f"out{i}"),
            "label": f"run{i}",
            **paths,
        }
        for i, meta in enumerate(({"dt": 1e-3}, {}))
    ]
    monkeypatch.setattr(cli.runio, "plan_apply_units", lambda *a, **k: units)
    monkeypatch.setattr(cli.runio, "build_applied_pointer", lambda *a, **k: {})
    return units


def test_apply_calibration_refuses_a_model_without_dt_before_applying_any(
    source, monkeypatch
):
    """Every unit's dt is resolved before the first is applied, as the GUI's apply does,
    so a model without one never leaves the other cameras applied and this one not."""
    _units_the_second_without_dt(monkeypatch, uncal=Path("u"))
    applied = []
    monkeypatch.setattr(
        cli.runio,
        "calibrate_mono_run",
        lambda record, *a, **k: applied.append(record) or [],
    )

    with pytest.raises(SystemExit) as refused:
        cli.apply_calibration_command(_apply_args(type_name="instantaneous"))

    assert str(refused.value) == f"apply-calibration: {cli.runio.DT_NOT_RESOLVED}"
    assert applied == []


def test_apply_stereo_refuses_a_model_without_dt_before_applying_any(
    source, monkeypatch
):
    _units_the_second_without_dt(monkeypatch, uncal1=Path("u1"), uncal2=Path("u2"))
    applied = []
    monkeypatch.setattr(
        cli.runio,
        "reconstruct_stereo_run",
        lambda record, *a, **k: applied.append(record) or ([], 0),
    )
    args = _apply_args(
        camera_pair=None,
        interpolator=None,
        uncalibrated_dir_cam1=None,
        uncalibrated_dir_cam2=None,
        type_name="instantaneous",
    )

    with pytest.raises(SystemExit) as refused:
        cli.apply_stereo_command(args)

    assert str(refused.value) == f"apply-stereo: {cli.runio.DT_NOT_RESOLVED}"
    assert applied == []


_UNIT_TESTS = Path(__file__).resolve().parent
_REPO = _UNIT_TESTS.parent
# Seconds allowed for a fresh interpreter to import the CLI and refuse.
_SUBPROCESS_TIMEOUT_S = 120

# Runs the real ``pivtools-cli apply-calibration --all-paths`` through ``cli.main`` on a
# source whose one planned model records no dt; only the config and the apply planner
# are stood in.
_DT_REFUSAL_THROUGH_MAIN = """\
import sys
from pathlib import Path
from types import SimpleNamespace

import pivtools_cli.calibration_cli as cal_cli
from pivtools_cli import cli
from test_calibration_cli_parity import _charuco_source, _FakeConfig

source = _charuco_source(Path(sys.argv[1]))
cal_cli.get_config = lambda: _FakeConfig(source)
record = SimpleNamespace(sc_z_offset=0.0, sc_tilt_x=0.0, sc_tilt_y=0.0, board_meta={})
cal_cli.runio.plan_apply_units = lambda *a, **k: [
    {"record": record, "uncal": Path("u"), "out": Path("out"), "label": "camera 1"}
]
sys.argv = [
    "pivtools-cli", "apply-calibration", "--all-paths", "--type-name", "instantaneous"
]
cli.main()
"""


@pytest.mark.parametrize(
    "console_encoding",
    [None, "cp1252"],
    ids=["this-machines-pipe", "cp1252-console"],
)
def test_a_refusal_holding_dt_reaches_a_pipe_as_utf8(tmp_path, console_encoding):
    """A pipe or redirect on Windows encodes with the ANSI code page, cp1252, which has
    no Δ, so Python writes it as the six characters \\u0394. ``main`` writes UTF-8
    whatever the code page, so the refusal reaches a log file as Δt. The cp1252 case
    sets the code page explicitly, so the check holds on every OS."""
    driver = tmp_path / "drive_main.py"
    driver.write_text(_DT_REFUSAL_THROUGH_MAIN, encoding="utf-8")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONIOENCODING", "PYTHONUTF8")
    }
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO), str(_UNIT_TESTS)])
    if console_encoding is not None:
        env["PYTHONIOENCODING"] = console_encoding

    done = subprocess.run(
        [sys.executable, str(driver), str(tmp_path)],
        cwd=_REPO,
        env=env,
        capture_output=True,
        timeout=_SUBPROCESS_TIMEOUT_S,
    )

    assert done.returncode == 1
    printed = done.stderr.decode("utf-8").rstrip()
    assert printed == f"apply-calibration: {cli.runio.DT_NOT_RESOLVED}"
    assert "Δt" in printed


def _stereo_apply_inputs(monkeypatch, interpolator_flag, **over):
    """What apply-stereo plans and reconstructs with, for one unit: the planner's
    ``camera_pair`` and ``model_type`` and the reconstruction's ``interpolator``."""
    unit = {
        "record": SimpleNamespace(
            sc_z_offset=0.0, sc_tilt_x=0.0, sc_tilt_y=0.0, board_meta={"dt": 1e-3}
        ),
        "uncal1": Path("u1"),
        "uncal2": Path("u2"),
        "out": Path("out"),
        "label": "run",
    }
    seen = {}

    def plan(
        config, source, board, stereo, type_name, *, camera_pair, model_type, **kw
    ):
        seen.update(camera_pair=camera_pair, model_type=model_type)
        seen["type_name"] = type_name
        return [unit]

    monkeypatch.setattr(cli.runio, "plan_apply_units", plan)
    monkeypatch.setattr(cli.runio, "build_applied_pointer", lambda *a, **k: {})

    def reconstruct(*args, interpolator, **kwargs):
        seen["interpolator"] = interpolator
        raise _Stop

    monkeypatch.setattr(cli.runio, "reconstruct_stereo_run", reconstruct)
    fields = dict(
        camera_pair=None,
        interpolator=interpolator_flag,
        uncalibrated_dir_cam1=None,
        uncalibrated_dir_cam2=None,
    )
    fields.update(over)
    with pytest.raises(_Stop):
        cli.apply_stereo_command(_apply_args(**fields))
    return seen


def _stereo_apply_kernel(monkeypatch, interpolator_flag):
    """The resample kernel apply-stereo hands the reconstruction, for one unit."""
    return _stereo_apply_inputs(monkeypatch, interpolator_flag)["interpolator"]


def test_apply_stereo_resamples_with_the_sidecar_interpolator(source, monkeypatch):
    cs.save_settings(source, {"rig": {"interpolator": "linear"}})
    assert _stereo_apply_kernel(monkeypatch, None) == "linear"


@pytest.mark.parametrize(
    "command, name",
    [
        ("detect_mono_command", "detect-charuco"),
        ("detect_stereo_command", "detect-stereo"),
    ],
)
def test_detect_refuses_a_datum_frame_past_the_views_before_reading_an_image(
    source, monkeypatch, command, name
):
    """The settings' Datum view lies past the views the command detects: it is refused
    with the GUI generate's sentence before any image is read, never an IndexError
    after every view is detected."""
    cs.save_settings(source, {"rig": {"datum_frame": 5}})
    monkeypatch.setattr(
        cli, "_load_views", lambda *a, **k: pytest.fail("an image was read")
    )

    with pytest.raises(SystemExit) as refused:
        getattr(cli, command)(_detect_args(camera=1))

    sentence = cs.DATUM_FRAME_OUTSIDE_VIEWS.format(datum_frame=5, n_views=2)
    assert str(refused.value) == f"{name}: {sentence}"


STAMP_FAULT = "disk full"


def _unstamped_unit(tmp_path: Path) -> dict:
    """One planned apply unit of a run whose config snapshot cannot be stamped."""
    return {
        "record": SimpleNamespace(
            sc_z_offset=0.0, sc_tilt_x=0.0, sc_tilt_y=0.0, board_meta={"dt": 1e-3}
        ),
        "base": tmp_path / "run",
        "uncal": Path("u"),
        "uncal1": Path("u1"),
        "uncal2": Path("u2"),
        "out": Path("out"),
        "label": "run",
    }


def _stamp_fails(monkeypatch, unit: dict) -> None:
    monkeypatch.setattr(cli.runio, "plan_apply_units", lambda *a, **k: [unit])
    monkeypatch.setattr(cli.runio, "build_applied_pointer", lambda *a, **k: {})

    def _fail(base, pointer):
        raise OSError(STAMP_FAULT)

    monkeypatch.setattr(cli.runio, "stamp_applied_calibration", _fail)


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_apply_prints_that_the_calibration_used_was_not_recorded(
    source, tmp_path, monkeypatch, capsys, stereo
):
    """The vectors are written but the run's config snapshot could not be stamped: the
    CLI prints the warning the GUI shows in its apply job, rather than dropping it."""
    unit = _unstamped_unit(tmp_path)
    _stamp_fails(monkeypatch, unit)
    if stereo:
        cs.save_settings(source, {"rig": {"interpolator": "linear"}})
        monkeypatch.setattr(
            cli.runio, "reconstruct_stereo_run", lambda *a, **k: ([], 0)
        )
        cli.apply_stereo_command(
            _apply_args(
                camera_pair=None,
                interpolator=None,
                uncalibrated_dir_cam1=None,
                uncalibrated_dir_cam2=None,
            )
        )
    else:
        monkeypatch.setattr(cli.runio, "calibrate_mono_run", lambda *a, **k: [])
        cli.apply_calibration_command(_apply_args(method="planar"))

    warning = (
        f"run: vectors written, but the calibration used was not recorded in the "
        f"run's config snapshot under {unit['base']} ({STAMP_FAULT})"
    )
    assert f"[calibration] warning: {warning}" in capsys.readouterr().out.splitlines()


def test_apply_stereo_interpolator_flag_wins_over_the_sidecar(source, monkeypatch):
    cs.save_settings(source, {"rig": {"interpolator": "linear"}})
    assert _stereo_apply_kernel(monkeypatch, "cubic") == "cubic"


def test_apply_stereo_refuses_a_hand_edited_interpolator_naming_the_file(
    source, monkeypatch
):
    path = cs.settings_path(source)
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["rig"]["interpolator"] = "bicubic"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        _stereo_apply_kernel(monkeypatch, None)
    assert [i.path for i in info.value.issues] == ["rig.interpolator"]
    assert str(path) in str(info.value)


def _bare_source(tmp_path, monkeypatch) -> Path:
    """A calibration source with no settings.yaml."""
    src = tmp_path / "bare"
    src.mkdir()
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    return src


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"interpolator": "linear"},
        {"interpolator": "linear", "camera_pair": "1,2", "model_type": "pinhole"},
    ],
)
def test_apply_stereo_without_settings_refuses_whatever_the_flags(
    tmp_path, monkeypatch, flags
):
    """No settings.yaml: refused naming the file, even with every stereo flag given.

    The stereo apply takes its camera pair, model type and kernel from the file, so
    a source with none would run on the defaults template's values."""
    src = _bare_source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    fields = dict(
        camera_pair=None,
        interpolator=None,
        uncalibrated_dir_cam1=None,
        uncalibrated_dir_cam2=None,
    )
    fields.update(flags)
    with pytest.raises(SystemExit) as info:
        cli.apply_stereo_command(_apply_args(**fields))
    assert str(info.value) == f"apply-stereo: {cs.missing_settings_message(src)}"
    assert str(cs.settings_path(src)) in str(info.value)
    assert not cs.settings_path(src).exists()


def test_apply_calibration_stereo_without_settings_refuses_naming_the_file(
    tmp_path, monkeypatch
):
    """apply-calibration dispatching to the stereo apply refuses a source with no
    settings.yaml in its own name."""
    src = tmp_path / "bare"
    src.mkdir()
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src, active="stereo"))
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    with pytest.raises(SystemExit) as info:
        cli.apply_calibration_command(_apply_args())
    assert str(info.value) == f"apply-calibration: {cs.missing_settings_message(src)}"


def _mono_apply_plan(monkeypatch, **over) -> dict:
    """The model type, camera and PIV result type apply-calibration hands the
    planner (mono)."""
    seen = {}

    def plan(config, source, board, stereo, type_name, *, camera, model_type, **kw):
        seen.update(camera=camera, model_type=model_type, type_name=type_name)
        raise _Stop

    monkeypatch.setattr(cli.runio, "plan_apply_units", plan)
    with pytest.raises(_Stop):
        cli.apply_calibration_command(_apply_args(**over))
    return seen


@pytest.mark.parametrize("flags", [{}, {"model_type": "pinhole"}])
def test_apply_calibration_mono_without_settings_refuses_whatever_the_flags(
    tmp_path, monkeypatch, flags
):
    """No settings.yaml: a planar apply is refused naming the file, even with
    --model-type given. With no file the board and model type would come from the
    defaults template."""
    src = _bare_source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    with pytest.raises(SystemExit) as info:
        cli.apply_calibration_command(_apply_args(**flags))
    assert str(info.value) == f"apply-calibration: {cs.missing_settings_message(src)}"
    assert not cs.settings_path(src).exists()


def test_apply_calibration_mono_reads_the_model_type_from_a_file_with_the_image_unset(
    tmp_path, monkeypatch
):
    """The mono apply calibrates vectors, not images: a settings file whose image
    format and type are unset (as init-settings writes it) gives the model type."""
    src = _bare_source(tmp_path, monkeypatch)
    cs.save_settings(
        src,
        {"board": charuco_board(), "methods": {"planar": {"model_type": "polynomial"}}},
    )
    assert cs.read_stored_settings(src)["image"]["image_format"] is None
    seen = _mono_apply_plan(monkeypatch)
    assert seen["model_type"] == "polynomial"


def test_apply_calibration_mono_model_type_flag_wins_over_the_file(source, monkeypatch):
    cs.save_settings(source, {"methods": {"planar": {"model_type": "polynomial"}}})
    seen = _mono_apply_plan(monkeypatch, model_type="pinhole")
    assert seen["model_type"] == "pinhole"


def test_apply_calibration_explicit_dirs_take_the_files_camera(source, monkeypatch):
    cs.save_settings(source, {"rig": {"camera": 2}})
    seen = _mono_apply_plan(
        monkeypatch,
        all_paths=False,
        uncalibrated_dir="u",
        calibrated_dir="c",
    )
    assert seen["camera"] == 2


EXPLICIT_DIRS = {"all_paths": False, "uncalibrated_dir": "u", "calibrated_dir": "c"}


@pytest.mark.parametrize(
    "flags, planned",
    [
        (
            {"type_name": "ensemble"},
            {"camera": None, "model_type": None, "type_name": "ensemble"},
        ),
        (
            {**EXPLICIT_DIRS, "camera": 2},
            {"camera": 2, "model_type": None, "type_name": None},
        ),
    ],
)
def test_apply_calibration_scale_factor_without_settings_plans_image_less(
    tmp_path, monkeypatch, flags, planned
):
    """A scale factor typed in without calibration images has no settings.yaml:
    its apply plans with no value from the defaults template, only what the flags
    name (the single record present; an explicit run reads no result type)."""
    src = _bare_source(tmp_path, monkeypatch)
    seen = _mono_apply_plan(monkeypatch, method="scale_factor", **flags)
    assert seen == planned
    assert not cs.settings_path(src).exists()


def test_apply_calibration_takes_the_result_type_from_the_file(source, monkeypatch):
    """With no --type-name, --all-paths calibrates the result type the GUI's apply
    selector saved (rig.piv_type), not a fixed 'instantaneous'."""
    cs.save_settings(source, {"rig": {"piv_type": "ensemble"}})
    assert _mono_apply_plan(monkeypatch)["type_name"] == "ensemble"


def test_apply_calibration_type_name_flag_wins_over_the_file(source, monkeypatch):
    cs.save_settings(source, {"rig": {"piv_type": "ensemble"}})
    seen = _mono_apply_plan(monkeypatch, type_name="instantaneous")
    assert seen["type_name"] == "instantaneous"


def test_apply_stereo_takes_the_result_type_from_the_file(source, monkeypatch):
    cs.save_settings(source, {"rig": {"piv_type": "ensemble"}})
    assert _stereo_apply_inputs(monkeypatch, None)["type_name"] == "ensemble"


def test_apply_calibration_scale_factor_without_settings_needs_a_type_name(
    tmp_path, monkeypatch
):
    _bare_source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    with pytest.raises(SystemExit) as info:
        cli.apply_calibration_command(_apply_args(method="scale_factor"))
    assert str(info.value) == (
        "apply-calibration: --all-paths needs the PIV result type to calibrate: "
        "pass --type-name instantaneous or --type-name ensemble (the source has no "
        "settings.yaml to give rig.piv_type)"
    )


def test_apply_calibration_scale_factor_without_settings_needs_a_camera(
    tmp_path, monkeypatch
):
    """An explicit run applies one camera's model: with no --camera and no file to
    give rig.camera, none is assumed."""
    _bare_source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    with pytest.raises(SystemExit) as info:
        cli.apply_calibration_command(
            _apply_args(method="scale_factor", **EXPLICIT_DIRS)
        )
    assert str(info.value) == (
        "apply-calibration: --uncalibrated-dir applies one camera's model: pass "
        "--camera (the source has no settings.yaml to give rig.camera)"
    )


@pytest.mark.parametrize(
    "command, flag",
    [
        ("detect-charuco", "--world-frame"),
        ("detect-stereo", "--world-frame"),
        ("detect-stereo", "--world-frame-cam2"),
    ],
)
def test_the_cli_takes_no_world_frame_clicks(command, flag, capsys):
    """Clicks live only in the model's inputs.mat: the CLI has no click inputs of its own."""
    import argparse

    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    with pytest.raises(SystemExit):
        parser.parse_args([command, flag, "clicks.json"])
    assert f"unrecognized arguments: {flag}" in capsys.readouterr().err
    assert not hasattr(cli, "_load_clicks") and not hasattr(cli, "_load_grid")


def test_apply_calibration_camera_help_says_where_the_camera_comes_from():
    import argparse

    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    subparsers = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    apply = subparsers.choices["apply-calibration"]
    helps = {flag: a.help for a in apply._actions for flag in a.option_strings}
    assert helps["--camera"] == (
        "camera whose model an explicit --uncalibrated-dir run applies (default: "
        "rig.camera in the source's settings.yaml); --all-paths applies every "
        "configured camera, so it takes no --camera"
    )
    assert helps["--type-name"] == (
        "PIV result type --all-paths calibrates, instantaneous or ensemble "
        "(default: rig.piv_type in the source's settings.yaml)"
    )


def _command_helps(command: str) -> dict:
    """``{flag: help}`` of one calibration command, as ``--help`` prints it."""
    import argparse

    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    subparsers = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    return {
        flag: a.help
        for a in subparsers.choices[command]._actions
        for flag in a.option_strings
    }


def test_global_frame_method_help_lists_only_the_methods_it_takes():
    """global-frame chains planar or scale-factor cameras: its --method help names
    those, not the stereo method argparse refuses."""
    helps = _command_helps("global-frame")

    assert "stereo" not in helps["--method"]
    assert "planar | scale_factor" in helps["--method"]


def test_apply_stereo_interpolator_help_names_only_what_the_settings_give():
    """The stereo model type is --model-type, else pinhole; the settings file gives the
    pair and the kernel, so the help says only that."""
    help_text = _command_helps("apply-stereo")["--interpolator"]

    assert "model type" not in help_text
    assert "camera pair" in help_text


def test_every_scale_factor_flag_has_its_own_help():
    """Each flag says what it does, so --frame's help does not read as --no-image's."""
    helps = _command_helps("scale-factor")

    assert all(helps[flag] for flag in helps), {
        flag: text for flag, text in helps.items() if not text
    }
    assert "--no-image" in helps["--frame"]


def test_detect_joint_docstring_names_the_settings_model_type_as_the_default():
    """--model-type defaults to the source's methods.planar.model_type, not pinhole."""
    doc = cli.detect_joint_command.__doc__

    assert "(default)" not in doc
    assert "methods.planar.model_type" in doc


def _global_frame_args(**over) -> SimpleNamespace:
    base = dict(source=None, method=None, model_type=None)
    base.update(over)
    return SimpleNamespace(**base)


def test_global_frame_without_settings_refuses_naming_the_file(tmp_path, monkeypatch):
    """global-frame reads the datum chain and the model type from settings.yaml: a
    source with none is refused naming the file, not run on the template."""
    src = _bare_source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    with pytest.raises(SystemExit) as info:
        cli.global_frame_command(_global_frame_args(model_type="pinhole"))
    assert str(info.value) == f"global-frame: {cs.missing_settings_message(src)}"
    assert not cs.settings_path(src).exists()


def test_global_frame_reads_a_settings_file_whose_image_is_unset(tmp_path, monkeypatch):
    """global-frame writes an offset into model records and reads no calibration
    image: a file whose image format and type are unset gives the datum and the
    model type."""
    src = _bare_source(tmp_path, monkeypatch)
    cs.save_settings(
        src,
        {
            "global_coordinates": {"datum_camera": 2, "datum_pixel": [10.0, 20.0]},
            "board": charuco_board(),
            "methods": {"planar": {"model_type": "polynomial"}},
        },
    )
    assert cs.read_stored_settings(src)["image"]["image_format"] is None
    seen = {}

    def load(model_dir, model_type):
        seen["model_type"] = model_type
        raise _Stop

    monkeypatch.setattr(cli.rec, "load_mono", load)
    with pytest.raises(_Stop):
        cli.global_frame_command(_global_frame_args())
    assert seen == {"model_type": "polynomial"}


def test_apply_stereo_reads_a_settings_file_whose_image_is_unset(tmp_path, monkeypatch):
    """The stereo apply resamples vectors, not calibration images: a file whose
    image format and type are still unset (as init-settings writes it) gives the
    camera pair, model type and kernel."""
    src = _bare_source(tmp_path, monkeypatch)
    cs.save_settings(
        src,
        {
            "rig": {"interpolator": "cubic", "camera_pair": [2, 3]},
            "board": charuco_board(),
        },
    )
    assert cs.read_stored_settings(src)["image"]["image_format"] is None
    seen = _stereo_apply_inputs(monkeypatch, None)
    assert seen == {
        "camera_pair": [2, 3],
        "model_type": "pinhole",
        "interpolator": "cubic",
        "type_name": "instantaneous",
    }


def test_apply_stereo_flags_win_over_the_settings_file(source, monkeypatch):
    cs.save_settings(source, {"rig": {"interpolator": "linear", "camera_pair": [2, 3]}})
    cs.save_settings(source, {"rig": {"piv_type": "ensemble"}})
    seen = _stereo_apply_inputs(
        monkeypatch,
        "cubic",
        camera_pair="1,4",
        model_type="pinhole",
        type_name="instantaneous",
    )
    assert seen == {
        "camera_pair": [1, 4],
        "model_type": "pinhole",
        "interpolator": "cubic",
        "type_name": "instantaneous",
    }


def _interpolator_flag():
    """The ``apply-stereo --interpolator`` argparse action."""
    import argparse

    parser = argparse.ArgumentParser()
    cli.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    subparsers = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    stereo = subparsers.choices["apply-stereo"]
    action = next(a for a in stereo._actions if "--interpolator" in a.option_strings)
    return parser, action


def test_the_interpolator_flag_takes_every_kernel_the_settings_file_takes():
    from pivtools_core.config_schema.calibration_sidecar import INTERPOLATORS

    parser, action = _interpolator_flag()
    assert tuple(action.choices) == INTERPOLATORS
    for kernel in INTERPOLATORS:
        args = parser.parse_args(["apply-stereo", "--interpolator", kernel])
        assert args.interpolator == kernel
    assert action.help == (
        "stereo cam2 resample kernel (default: rig.interpolator in the source's "
        "settings.yaml, which apply-stereo always needs: it also gives the camera "
        "pair)"
    )


def test_camera_with_all_paths_refused(source, monkeypatch):
    monkeypatch.setattr(
        cli.runio, "plan_apply_units", lambda *a, **k: pytest.fail("planned")
    )
    with pytest.raises(
        SystemExit, match="--camera needs an explicit --uncalibrated-dir"
    ):
        cli.apply_calibration_command(_apply_args(camera=2))


# ---------------------------------------------------------------------------
# (i) detect-stereo is pinhole-only
# ---------------------------------------------------------------------------


def test_detect_stereo_refuses_polynomial(source, monkeypatch):
    _stub_loading(monkeypatch)
    with pytest.raises(SystemExit, match="pinhole"):
        cli.detect_stereo_command(_detect_args(model_type="polynomial"))


# ---------------------------------------------------------------------------
# (j) dead helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["_count_views", "_read_json_maybe", "_parse_fiducials"]
)
def test_dead_helpers_removed(name):
    assert not hasattr(cli, name)


# ---------------------------------------------------------------------------
# 9 CLI honesty: one-line errors, traceback only under debug
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad value"),
        FileNotFoundError("no file"),
        InputsCorrupt(Path("/m"), Path("/m/inputs.mat"), OSError("torn")),
    ],
)
def test_main_reports_error_line(monkeypatch, capsys, exc):
    def _raise(_args):
        raise exc

    monkeypatch.delenv("PIVTOOLS_DEBUG", raising=False)
    monkeypatch.setattr(cli, "init_settings_command", _raise)
    monkeypatch.setattr(sys, "argv", ["pivtools-cli", "init-settings"])
    with pytest.raises(SystemExit) as info:
        top_cli.main()
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {exc}"
    assert "Traceback" not in err


@pytest.mark.parametrize("how", ["flag", "env"])
def test_main_debug_keeps_traceback(monkeypatch, how):
    def _raise(_args):
        raise ValueError("bad value")

    monkeypatch.setattr(cli, "init_settings_command", _raise)
    argv = ["pivtools-cli", "init-settings"]
    if how == "flag":
        monkeypatch.delenv("PIVTOOLS_DEBUG", raising=False)
        argv = ["pivtools-cli", "--debug", "init-settings"]
    else:
        monkeypatch.setenv("PIVTOOLS_DEBUG", "1")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="bad value"):
        top_cli.main()


# ---------------------------------------------------------------------------
# Stereo: the frame inputs the GUI saved
# ---------------------------------------------------------------------------


def _dotboard_stereo_source(tmp_path: Path) -> Path:
    src = tmp_path / "calib"
    src.mkdir()
    cs.save_settings(
        src,
        {
            "image": {
                "image_format": "c%05d.tif",
                "image_type": "standard",
                "n_views": 2,
            },
            "rig": {"dt": 1e-3, "camera_pair": [1, 2]},
            "board": dot_board(pitch_mm=5.0),
        },
    )
    return src


def _picks(origin) -> dict:
    """One camera's world-frame picks as the GUI sends them."""
    return {
        "origin": list(origin),
        "x_axis": [origin[0] + 40.0, origin[1]],
        "y_axis": [origin[0], origin[1] - 40.0],
    }


# The stub detection: a dot every STUB_DOT_PX pixels, so every pick in these tests lands on
# a dot (the click files' origins and their 40 px +X / +Y offsets are multiples of it).
STUB_DOT_PX = 10.0


def _stub_dots():
    """A flat dot board seen square-on: columns right, rows down the image, 5 mm pitch."""
    from fixtures.frames import drawing_points, front_labels

    from pivtools_gui.calibration.detection.base import DetectionResult

    cols, rows = np.meshgrid(np.arange(41), np.arange(31))
    grid = np.column_stack([cols.ravel(), rows.ravel()])
    lattice, level = front_labels(len(grid))
    return DetectionResult(
        success=True,
        board_type="dotboard",
        image_points=grid * STUB_DOT_PX + np.array([0.0, 50.0]),
        board_local_points=drawing_points(grid, 5.0),
        grid_indices=grid,
        spacing_mm=5.0,
        lattice=lattice,
        level=level,
    )


def _stub_stereo_solve(monkeypatch, seen: list):
    """Real detections and a real inputs.mat; only the solve and record save are stubbed."""
    monkeypatch.setattr(
        cli, "_load_views", lambda *a, **k: [np.zeros((8, 8), np.uint8)] * 2
    )

    class _Det:
        def detect(self, _img):
            return _stub_dots()

    monkeypatch.setattr(cli, "build_detector", lambda board, params: _Det())
    monkeypatch.setattr(
        cli,
        "detect_set",
        lambda board, params, images, names, on_view=None: [
            _Det().detect(i) for i in images
        ],
    )
    model = SimpleNamespace(image_size=(8, 8), rms=0.1)
    record = SimpleNamespace(
        model1=model,
        model2=model,
        R_stereo=np.eye(3),
        T_stereo=np.zeros(3),
        board_meta={"geometry": {"board_type": "dotboard"}},
    )

    class _Cal:
        def __init__(self, **kwargs):
            pass

        def run_stereo(self, *a, **kwargs):
            seen.append(kwargs)
            return record

    monkeypatch.setattr(cli, "StereoCalibrator", _Cal)
    monkeypatch.setattr(cli.rec, "save_stereo", lambda r, d: Path(d) / "stub.mat")


def _saved_frame(src: Path, **fields) -> None:
    """Store frame inputs in the stereo sidecar, as the GUI's click route does."""
    from pivtools_gui.calibration.inputs_store import save_inputs

    mdir = cli.rec.stereo_model_dir_for_source(src, 1, 2, "dotboard")
    save_inputs(mdir, path_type="stereo", board_type="dotboard", **fields)


def test_cli_stereo_reads_camera_1s_saved_datum_clicks(tmp_path, monkeypatch):
    from pivtools_gui.calibration.world_frame import label_clicks

    src = _dotboard_stereo_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    seen: list = []
    _stub_stereo_solve(monkeypatch, seen)
    record = label_clicks(_stub_dots(), _picks((100, 200)), [15.0, -5.0])
    other = label_clicks(_stub_dots(), _picks((300, 210)), None)
    _saved_frame(src, clicks={1: {1: record, 2: other}, 2: {1: other}})

    cli.detect_stereo_command(_detect_args())
    cli.detect_stereo_command(_detect_args())

    # Camera 1's datum record is the frame, on a re-run too; no other record is read as it.
    assert [kw["clicks"] for kw in seen] == [record, record]
    assert [kw["origin_mm"] for kw in seen] == [None, None]
    assert record["origin"]["index"] == [10, 15]


def test_cli_stereo_reads_the_typed_origin_mm_of_a_datum_without_clicks(
    tmp_path, monkeypatch
):
    src = _dotboard_stereo_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    seen: list = []
    _stub_stereo_solve(monkeypatch, seen)
    _saved_frame(src, origin_mm=[7.0, -2.0])

    cli.detect_stereo_command(_detect_args())

    assert (seen[0]["clicks"], seen[0]["origin_mm"]) == (None, [7.0, -2.0])


def _stub_mono_solve(monkeypatch, saved: list):
    """Real detections and a real inputs.mat; only the solve and record save are stubbed."""
    monkeypatch.setattr(
        cli, "_load_views", lambda *a, **k: [np.zeros((8, 8), np.uint8)] * 3
    )

    class _Det:
        def detect(self, _img):
            return _stub_dots()

    monkeypatch.setattr(cli, "build_detector", lambda board, params: _Det())
    monkeypatch.setattr(
        cli,
        "detect_set",
        lambda board, params, images, names, on_view=None: [
            _Det().detect(i) for i in images
        ],
    )
    record = SimpleNamespace(
        camera_model=SimpleNamespace(image_size=(8, 8), rms=0.1),
        board_meta={"geometry": {"board_type": "dotboard"}},
    )

    class _Cal:
        def __init__(self, **kwargs):
            pass

        def run_mono(self, *a, **kwargs):
            return record

    monkeypatch.setattr(cli, "Calibrator", _Cal)

    def _save(r, d):
        saved.append(r)
        return Path(d) / "stub.mat"

    monkeypatch.setattr(cli.rec, "save_mono", _save)
    monkeypatch.setattr(cli, "_model_rms_str", lambda _model: "rms stub")


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_the_cli_record_names_the_view_its_world_frame_was_set_on(
    tmp_path, monkeypatch, stereo
):
    """The settings' datum frame 2 (the second view) and camera 1 are stamped into the
    record's geometry, as the GUI's generate stamps them."""
    src = _dotboard_stereo_source(tmp_path)
    settings = cs.load_settings(src)
    settings["image"]["n_views"] = 3
    settings["rig"]["datum_frame"] = 2
    cs.save_settings(src, settings)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    if stereo:
        seen: list = []
        _stub_stereo_solve(monkeypatch, seen)
        monkeypatch.setattr(
            cli, "_load_views", lambda *a, **k: [np.zeros((8, 8), np.uint8)] * 3
        )
        saved: list = []
        monkeypatch.setattr(
            cli.rec,
            "save_stereo",
            lambda r, d: saved.append(r) or Path(d) / "stub.mat",
        )
        cli.detect_stereo_command(_detect_args())
    else:
        saved = []
        _stub_mono_solve(monkeypatch, saved)
        cli.detect_mono_command(_detect_args(camera=1))

    geometry = saved[0].board_meta["geometry"]
    assert (geometry["datum_frame"], geometry["datum_camera"]) == (2, 1)


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_a_frame_saved_while_the_cli_solves_refuses_before_the_model_is_written(
    tmp_path, monkeypatch, stereo
):
    """The GUI saves a typed origin while the CLI solves: the CLI writes its detections
    first, as the GUI generate does, and that write refuses, so no model carries a
    world frame the saved inputs no longer hold."""
    from pivtools_gui.calibration.inputs_store import save_inputs

    src = _dotboard_stereo_source(tmp_path)
    monkeypatch.setattr(cli, "get_config", lambda: _FakeConfig(src))
    saved: list = []
    if stereo:
        _stub_stereo_solve(monkeypatch, [])
        mdir = cli.rec.stereo_model_dir_for_source(src, 1, 2, "dotboard")
        monkeypatch.setattr(
            cli.rec, "save_stereo", lambda r, d: saved.append(r) or Path(d) / "s.mat"
        )
        solver, method = "StereoCalibrator", "run_stereo"
    else:
        _stub_mono_solve(monkeypatch, saved)
        mdir = cli.rec.mono_model_dir_for_source(src, 1, "dotboard")
        solver, method = "Calibrator", "run_mono"
    stub = getattr(cli, solver)

    class _GuiSavesMeanwhile(stub):
        def solve(self, *a, **kwargs):
            save_inputs(
                mdir, path_type="mono", board_type="dotboard", origin_mm=[3.0, 4.0]
            )
            return getattr(stub, method)(self, *a, **kwargs)

    setattr(_GuiSavesMeanwhile, method, _GuiSavesMeanwhile.solve)
    monkeypatch.setattr(cli, solver, _GuiSavesMeanwhile)
    command = cli.detect_stereo_command if stereo else cli.detect_mono_command

    with pytest.raises(ValueError, match="changed while this model was being solved"):
        command(_detect_args(camera=1))

    assert saved == []


def test_main_reports_inputs_read_error(monkeypatch, capsys):
    from pivtools_gui.calibration.inputs_store import InputsReadError

    def _raise(_args):
        raise InputsReadError("inputs.mat could not be read: permission denied")

    monkeypatch.delenv("PIVTOOLS_DEBUG", raising=False)
    monkeypatch.setattr(cli, "init_settings_command", _raise)
    monkeypatch.setattr(sys, "argv", ["pivtools-cli", "init-settings"])
    with pytest.raises(SystemExit) as info:
        top_cli.main()
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert err.strip() == "error: inputs.mat could not be read: permission denied"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
