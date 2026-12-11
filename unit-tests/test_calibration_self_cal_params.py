"""Self-calibration count parameters must be positive integers, named on failure.

``/calibration/self_cal/run`` read ``int(data.get("n_images", 20))``: an explicit
null raised TypeError (HTTP 500) and 0 reached ``load_particle_pairs``, which
divides by it. The stored block was read with ``int(sc.get(..., 0))``, turning a
missing field into a fabricated 0. Both now raise ValueError naming the field and
the routes return ``success: false``.
"""

from __future__ import annotations

import pytest
from fixtures.backend_app import backend_client
from test_calibration_self_cal import (  # noqa: E402  (sibling-test reuse, as elsewhere)
    _FakeResult,
    _stereo_record,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core.config import CalibrationSourceError
from pivtools_gui.calibration import self_cal as SC


class _NoSourceConfig:
    """A config with no calibration source: the routes take theirs from the request."""

    calibration: dict = {}

    def get_calibration_source(self, idx):
        raise CalibrationSourceError("No calibration source set yet.")


@pytest.fixture
def client(tmp_path, monkeypatch):
    record = _stereo_record()
    monkeypatch.setattr(
        V,
        "_stereo_locators",
        lambda get: (tmp_path, 1, 2, "dotboard", tmp_path / "model", tmp_path / "fig"),
    )
    monkeypatch.setattr(V.rec, "load_stereo", lambda *a, **k: record)
    monkeypatch.setattr(V, "get_config", lambda: _NoSourceConfig())
    monkeypatch.setattr(V, "_model_type_arg", lambda *a, **k: None)

    def _no_job(*a, **k):
        raise AssertionError("an invalid request must not start a job")

    monkeypatch.setattr(V.job_manager, "create_job", _no_job)
    return backend_client(V.calibration_bp), record


@pytest.mark.parametrize(
    "field, value",
    [("n_images", None), ("n_images", 0), ("window_size", -8), ("window_size", None)],
)
def test_run_rejects_non_positive_counts(client, field, value):
    c, _record = client
    r = c.post("/calibration/self_cal/run", json={field: value})
    out = r.get_json()
    assert r.status_code == 400, out
    assert out["success"] is False
    assert out["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field=field, minimum=1, value=value
    )


def _block(**overrides) -> dict:
    block = SC.baked_block(
        _FakeResult(z=1.0, tx=0.0, ty=0.0, conv=True, rms=0.1, n=3),
        {},
        n_images=20,
        window_size=64,
        overlap=50.0,
    )
    block.update(overrides)
    return block


@pytest.mark.parametrize("field", ["n_images", "window_size", "n_iterations"])
def test_payload_rejects_missing_or_zero_stored_count(field):
    block = _block()
    del block[field]
    with pytest.raises(ValueError) as missing:
        V._self_cal_payload(_stereo_record(self_cal=block))
    assert str(missing.value) == V.SELF_CAL_BLOCK_STALE.format(fields=field)
    with pytest.raises(ValueError, match=f"self_cal.{field} must be a positive"):
        V._self_cal_payload(_stereo_record(self_cal=_block(**{field: 0})))


def test_payload_valid_block():
    payload = V._self_cal_payload(_stereo_record(self_cal=_block()))
    assert (payload["n_images"], payload["window_size"], payload["n_iterations"]) == (
        20,
        64,
        3,
    )


def test_result_route_reports_bad_block(client):
    c, record = client
    record.self_cal = _block(n_images=0)
    out = c.get("/calibration/self_cal/result").get_json()
    assert out["success"] is False
    assert out["error"] == "self_cal.n_images must be a positive integer (got 0)"


@pytest.mark.parametrize("bad", [0, -3])
def test_load_particle_pairs_rejects_non_positive_n_images(bad):
    """The division by n_images is guarded for every caller (GUI and CLI)."""
    with pytest.raises(ValueError, match="n_images must be a positive integer"):
        SC.load_particle_pairs(None, 0, 1, 2, bad)


# The fields of a stored block the payload reports beside the counts: every block this
# code writes (SC.baked_block) carries each of them.
_REPORTED = (
    "fitted_z_offset",
    "fitted_tilt_x",
    "fitted_tilt_y",
    "baked",
    "converged",
    "final_rms_disparity",
    "overlap",
    "source",
    "n_bakes",
)


def test_every_stored_block_carries_each_reported_field():
    """The writer is what the refusal below holds a block to."""
    assert set(V.SELF_CAL_REPORTED_FIELDS) == set(_REPORTED) | {
        "n_iterations",
        "n_images",
        "window_size",
    }
    assert set(V.SELF_CAL_REPORTED_FIELDS) <= set(_block())


@pytest.mark.parametrize("field", _REPORTED)
def test_result_route_refuses_a_block_missing_a_reported_field_as_stale(client, field):
    """A stored block without a field this code always writes is stale: it is refused
    naming the field, never answered with a zero, an applied value or a stand-in."""
    c, record = client
    block = _block()
    del block[field]
    record.self_cal = block

    out = c.get("/calibration/self_cal/result").get_json()

    assert out.get("success") is False, out
    assert out == {
        "success": False,
        "exists": True,
        "has_self_calibration": True,
        "error": V.SELF_CAL_BLOCK_STALE.format(fields=field),
    }


@pytest.mark.parametrize("field", ["final_rms_disparity", "overlap", "fitted_tilt_x"])
def test_a_non_finite_stored_value_is_answered_null(client, field):
    c, record = client
    record.self_cal = _block(**{field: float("nan")})

    out = c.get("/calibration/self_cal/result").get_json()

    reported = "tilt_x" if field == "fitted_tilt_x" else field
    assert out["exists"] is True and out[reported] is None, out
