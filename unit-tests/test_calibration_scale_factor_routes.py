"""Image-less scale-factor generate: the GUI route and the CLI command.

Drives the REAL handlers against a tmp workspace with ``get_config`` mocked. The
scale-factor map needs no image: the GUI's "Use calibration images" toggle sends an
explicit ``use_image: false`` and the CLI takes ``--no-image``; both must build and
save the model without reading a frame and without an existing model, and skip the
proof figure. Without either flag the image path must still be the one taken —
image-less is opt-in, not a silent rescue on a failed image load.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest
from fixtures.backend_app import backend_client

import pivtools_cli.calibration_cli as c2
import pivtools_core.calibration_settings as cs
import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.pipeline import build_scale_factor_record


class _FakeConfig:
    camera_count = 1

    def __init__(self, base):
        self._base = base
        self.calibration = {}

    def get_calibration_source(self, idx):
        return self._base


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    return backend_client(V.calibration_bp), tmp_path


def _never_read_image(*args, **kwargs):
    raise AssertionError("image must not be read in image-less generate")


class _FrameLoader:
    """Stand-in frame reader that counts its calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return np.zeros((300, 400), np.uint8)


_GENERATE_BODY = {
    "source_path_idx": 0,
    "camera": 1,
    "px_per_mm": 4.0,
    "origin_px": [30.0, 40.0],
    "x_dir": "right",
    "y_dir": "up",
    "dt": 0.5,
}


def test_generate_no_image_needs_no_existing_model(env, monkeypatch):
    """First-time image-less generate: no frame read, no prior model, no figure."""
    client, base = env
    monkeypatch.setattr(V, "read_calibration_image", _never_read_image)
    model_dir = rec.mono_model_dir_for_source(base, 1, "scale_factor")
    assert not model_dir.exists()

    r = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False},
    )
    data = r.get_json()
    assert data["success"] is True, data.get("error")
    assert data["figures"] == []
    assert not (model_dir.parent / "figures").exists()

    m = client.get(
        "/calibration/model",
        query_string={"method": "scale_factor", "camera": 1, "source_path_idx": 0},
    ).get_json()
    assert m["exists"] is True and m["model_type"] == "scale_factor"
    assert m["px_per_mm"] == pytest.approx(4.0)
    assert list(m["origin_px"]) == pytest.approx([30.0, 40.0])
    assert m["dt"] == pytest.approx(0.5)


def test_load_model_without_stamped_dt_is_refused_as_older(env):
    """Every scale factor written now stamps its dt; a record without one was made by an
    older PIVTOOLs and is refused with the regenerate sentence, never shown with a
    null or made-up dt."""
    client, base = env
    record = build_scale_factor_record(
        camera=1,
        origin_px=(10.0, 20.0),
        px_per_mm=2.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
        frame_idx=1,
    )
    del record.board_meta["dt"]
    path = rec.save_mono(record, rec.mono_model_dir_for_source(base, 1, "scale_factor"))

    m = client.get(
        "/calibration/model",
        query_string={"method": "scale_factor", "camera": 1, "source_path_idx": 0},
    ).get_json()
    assert m == {"exists": False, "error": rec.DT_NOT_RECORDED.format(path=path)}


def test_generate_no_image_overwrites_existing_model(env, monkeypatch):
    client, base = env
    monkeypatch.setattr(V, "read_calibration_image", _never_read_image)
    model_dir = rec.mono_model_dir_for_source(base, 1, "scale_factor")
    rec.save_mono(
        build_scale_factor_record(
            camera=1,
            origin_px=(10.0, 20.0),
            px_per_mm=2.0,
            dt=1.0,
            x_dir="right",
            y_dir="up",
        ),
        model_dir,
    )

    r = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False},
    )
    assert r.get_json()["success"] is True

    record = rec.load_mono(model_dir, "scale_factor")
    assert 1.0 / record.camera_model.mm_per_pixel == pytest.approx(4.0)
    assert record.board_meta["dt"] == pytest.approx(0.5)


def test_generate_default_still_loads_image(env, monkeypatch):
    """No ``use_image`` key -> the image path runs; image-less is never silent."""
    client, _ = env
    loader = _FrameLoader()
    monkeypatch.setattr(V, "read_calibration_image", loader)

    r = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "no_figures": True},
    )
    assert r.get_json()["success"] is True
    assert loader.calls == 1


def test_a_proof_figure_that_cannot_be_written_is_named_in_the_answer(env, monkeypatch):
    """The proof figure, when its output cannot be written (a folder where the file
    goes), is named in ``figures_unwritten`` with its reason; the model is saved."""
    client, base = env
    monkeypatch.setattr(V, "read_calibration_image", _FrameLoader())
    figd = rec.mono_model_dir_for_source(base, 1, "scale_factor").parent / "figures"
    (figd / "scale_factor.png").mkdir(parents=True)
    (figd / "scale_factor.png" / "keep.txt").write_text("a folder where a figure goes")

    data = client.post("/calibration/scale_factor/generate", json=_GENERATE_BODY)

    body = data.get_json()
    assert body["success"] is True, body
    assert list(body["figures_unwritten"]) == ["scale_factor.png"], body
    assert body["figures_unwritten"]["scale_factor.png"].split(":")[0] in {
        "PermissionError",
        "IsADirectoryError",
    }


def test_generate_default_image_failure_is_not_rescued(env, monkeypatch):
    """A failed frame read fails the request; it never falls back to image-less."""
    client, base = env

    def _missing(*args, **kwargs):
        raise FileNotFoundError("no calibration image")

    monkeypatch.setattr(V, "read_calibration_image", _missing)

    data = client.post(
        "/calibration/scale_factor/generate", json=_GENERATE_BODY
    ).get_json()
    assert data["success"] is False
    assert "no calibration image" in data["error"]
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()


def test_record_with_removed_image_size_fields_still_loads(tmp_path, monkeypatch):
    """Records written before ``image_size`` was dropped carry two extra fields.

    The reader does not read them, so such a record loads unchanged — no contract
    bump, no re-generate.
    """
    current_writer = rec._scale_factor_to_dict

    def _pre_change_writer(sf):
        return {**current_writer(sf), "image_width": 1600, "image_height": 1200}

    monkeypatch.setattr(rec, "_scale_factor_to_dict", _pre_change_writer)
    path = rec.save_mono(
        build_scale_factor_record(
            camera=1,
            origin_px=(10.0, 20.0),
            px_per_mm=2.0,
            dt=1.0,
            x_dir="right",
            y_dir="up",
        ),
        tmp_path / "model",
    )

    record = rec.load_mono(path, "scale_factor")
    assert record.camera_model.mm_per_pixel == pytest.approx(0.5)
    assert list(record.camera_model.origin_px) == pytest.approx([10.0, 20.0])


def _cli_args(source, **overrides):
    base = dict(
        source=str(source),
        camera=1,
        image_format=None,
        frame=None,
        px_per_mm=4.0,
        dt=0.5,
        origin=[30.0, 40.0],
        origin_mm=None,
        x_dir="right",
        y_dir="up",
        no_figures=False,
        no_image=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_cli_no_image_skips_frame_load(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", _never_read_image)

    path = c2.scale_factor_command(_cli_args(tmp_path, no_image=True))

    record = rec.load_mono(path, "scale_factor")
    assert 1.0 / record.camera_model.mm_per_pixel == pytest.approx(4.0)
    assert not (path.parent.parent / "figures").exists()


def test_cli_default_still_loads_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    loader = _FrameLoader()
    monkeypatch.setattr(c2, "_load_one", loader)

    # image_format has no silent default — the frame-loading path requires it
    # from --image-format or the sidecar.
    path = c2.scale_factor_command(
        _cli_args(tmp_path, no_figures=True, image_format="calib%05d.png")
    )

    assert loader.calls == 1
    assert rec.load_mono(path, "scale_factor").camera_model.x_dir == "right"


def test_cli_refuses_a_mirrored_direction_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", _never_read_image)
    with pytest.raises(ValueError, match="mirrored"):
        c2.scale_factor_command(_cli_args(tmp_path, no_image=True, y_dir="down"))
    assert not rec.mono_model_dir_for_source(tmp_path, 1, "scale_factor").exists()


def _stored_axes(source, x_dir, y_dir):
    """A source whose settings file stores the scale-factor axes ``x_dir``/``y_dir``."""
    cs.save_settings(
        source,
        {
            "image": {"image_format": "calib%05d.tif", "image_type": "standard"},
            "methods": {"scale_factor": {"x_dir": x_dir, "y_dir": y_dir}},
        },
    )


def test_cli_axes_default_to_the_sources_stored_pair(tmp_path, monkeypatch):
    """Without --x-dir/--y-dir the CLI builds the frame the GUI would for this source:
    the pair stored in its settings file, not the template's."""
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", _never_read_image)
    _stored_axes(tmp_path, "left", "down")

    path = c2.scale_factor_command(
        _cli_args(tmp_path, no_image=True, x_dir=None, y_dir=None)
    )

    sf = rec.load_mono(path, "scale_factor").camera_model
    assert (sf.x_dir, sf.y_dir) == ("left", "down")


def test_cli_axis_flags_override_the_stored_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", _never_read_image)
    _stored_axes(tmp_path, "left", "down")

    path = c2.scale_factor_command(
        _cli_args(tmp_path, no_image=True, x_dir="up", y_dir="left")
    )

    sf = rec.load_mono(path, "scale_factor").camera_model
    assert (sf.x_dir, sf.y_dir) == ("up", "left")


def test_cli_axis_flags_have_no_parser_default():
    """The parser leaves the axes unset, so the run reads them from the source."""
    parser = argparse.ArgumentParser()
    c2.register_calibration_subparsers(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(["scale-factor", "--px-per-mm", "4", "--origin", "1", "2"])
    assert (args.x_dir, args.y_dir) == (None, None)


def test_generate_route_refuses_a_mirrored_direction_pair(env):
    client, base = env
    data = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False, "x_dir": "up", "y_dir": "right"},
    ).get_json()
    assert data["success"] is False
    assert "mirrored" in data["error"]
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()


@pytest.mark.parametrize("key", ["x_dir", "y_dir"])
def test_generate_route_refuses_a_request_without_an_axis_direction(env, key):
    """The GUI sends both directions; the route has no default of its own."""
    client, base = env
    body = {k: v for k, v in _GENERATE_BODY.items() if k != key}
    data = client.post(
        "/calibration/scale_factor/generate", json={**body, "use_image": False}
    ).get_json()
    assert data["success"] is False
    assert key in data["error"]
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()


def test_generate_route_reports_the_direction_pair(env):
    client, _ = env
    data = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False, "x_dir": "down", "y_dir": "right"},
    ).get_json()
    assert data["success"] is True, data.get("error")
    assert (data["x_dir"], data["y_dir"]) == ("down", "right")
    assert "swap_axes" not in data and "col_sign" not in data


@pytest.mark.parametrize("value", [True, False])
def test_generate_route_refuses_swap_axes_by_name(env, value):
    """``swap_axes`` is gone: the frame is an (x_dir, y_dir) pair. A request still
    carrying it is refused, naming it and the pairs, and nothing is saved."""
    client, base = env
    data = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False, "swap_axes": value},
    ).get_json()
    assert data["success"] is False
    assert "swap_axes" in data["error"]
    assert "x_dir" in data["error"] and "y_dir" in data["error"]
    assert "(right, up)" in data["error"]
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()


def test_model_route_refuses_a_contract_1_scale_factor_record(env):
    """A scale-factor record in the older layout answers with the recalibrate sentence,
    not a server error."""
    from fixtures.stale import rewrite_mat

    client, base = env
    path = rec.save_mono(
        build_scale_factor_record(
            camera=1,
            origin_px=(10.0, 20.0),
            px_per_mm=2.0,
            dt=1.0,
            x_dir="right",
            y_dir="up",
        ),
        rec.mono_model_dir_for_source(base, 1, "scale_factor"),
    )
    rewrite_mat(
        path,
        replace={
            "contract_version": 1,
            "scale_factor_model": {
                "origin_px": np.array([[10.0, 20.0]]),
                "mm_per_pixel": 0.5,
                "swap_axes": 1,
                "col_sign": 1,
                "row_sign": -1,
            },
        },
    )
    r = client.get(
        "/calibration/model",
        query_string={"method": "scale_factor", "camera": 1, "source_path_idx": 0},
    )
    assert r.status_code == 200
    m = r.get_json()
    assert m["exists"] is False
    assert "made by an older PIVTOOLs, please recalibrate" in m["error"]


# ---- dt must be finite and > 0 (velocity ~ 1/dt) -------------------------------------


@pytest.mark.parametrize("bad", [0, -1e-3, float("nan"), float("inf")])
def test_resolve_dt_rejects_non_positive_explicit(bad):
    from pivtools_gui.calibration import runio

    with pytest.raises(ValueError, match="dt"):
        runio.resolve_dt(bad, None)


@pytest.mark.parametrize("bad", [0.0, -2e-4, float("nan")])
def test_resolve_dt_rejects_non_positive_stamped(bad):
    from pivtools_gui.calibration import runio

    with pytest.raises(ValueError, match="model-stamped"):
        runio.resolve_dt(None, bad)


def test_resolve_dt_accepts_positive():
    from pivtools_gui.calibration import runio

    assert runio.resolve_dt(None, 1e-4) == 1e-4
    assert runio.resolve_dt(2e-4, 1e-4) == 2e-4


@pytest.mark.parametrize("bad", [0, -1e-3, float("nan")])
def test_build_scale_factor_record_rejects_bad_dt(bad):
    with pytest.raises(ValueError, match="dt"):
        build_scale_factor_record(
            camera=1,
            origin_px=(0.0, 0.0),
            px_per_mm=4.0,
            dt=bad,
            x_dir="right",
            y_dir="up",
        )


def test_generate_route_rejects_zero_dt(env):
    client, base = env
    data = client.post(
        "/calibration/scale_factor/generate",
        json={**_GENERATE_BODY, "use_image": False, "dt": 0},
    ).get_json()
    assert data["success"] is False
    assert "dt" in data["error"]
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()


def test_cli_scale_factor_rejects_zero_dt(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", _never_read_image)
    with pytest.raises(SystemExit, match="dt"):
        c2.scale_factor_command(_cli_args(tmp_path, no_image=True, dt=0.0))


def test_apply_route_rejects_zero_dt_before_job_starts(env, monkeypatch):
    """Request dt=0 -> success False, and no job is created."""
    import types

    client, base = env
    full_cfg = types.SimpleNamespace(vector_format="%05d.mat")
    monkeypatch.setattr(V, "get_config", lambda: full_cfg)
    monkeypatch.setattr(V, "_cfg", lambda: {"active": "scale_factor"})
    monkeypatch.setattr(V, "_source_path", lambda idx: base)
    unit = {
        "stereo": False,
        "record": types.SimpleNamespace(board_meta={"dt": 1e-4}),
        "label": "u",
        "out": base / "out",
    }
    monkeypatch.setattr(V, "_apply_units", lambda *a, **k: [unit])

    def _no_job(*a, **k):
        raise AssertionError("job must not start with an invalid dt")

    monkeypatch.setattr(V.job_manager, "create_job", _no_job)

    data = client.post(
        "/calibration/apply",
        json={"source_path_idx": 0, "method": "scale_factor", "dt": 0},
    ).get_json()
    assert data["success"] is False
    assert "dt" in data["error"]


def test_generate_route_refuses_a_request_without_a_camera(env):
    """The tab sends the camera it shows; a request naming none is refused by name,
    never solved and saved as camera 1."""
    client, base = env
    body = {k: v for k, v in _GENERATE_BODY.items() if k != "camera"}
    r = client.post(
        "/calibration/scale_factor/generate", json={**body, "use_image": False}
    )
    assert r.status_code == 400
    assert r.get_json() == {
        "success": False,
        "error": V.CAMERA_REQUIRED.format(field="camera"),
    }
    assert not rec.mono_model_dir_for_source(base, 1, "scale_factor").exists()
