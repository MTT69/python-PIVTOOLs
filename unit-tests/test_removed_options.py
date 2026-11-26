"""Removed options fail loudly when the config is read.

* ``biharmonic`` infill is removed. Harmonic is the final-pass default in both
  pipelines. A config naming ``biharmonic`` raises, naming the key and the allowed
  values (the template default was ``biharmonic``, so every older config names it).
* The ``blackman`` and ``gaussiantop`` tapers are removed. ``window_type`` is checked
  when it is read, in both pipelines.
* ``predictor_boundary_conditions`` is deleted. The key in an old config is not read
  anywhere, so the vectors are the same with or without it.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from accuracy_fields import render_particles_integrated, seed_for
from corrplane_debug_utils import make_config, run_correlator

from pivtools_cli.cli import create_default_config
from pivtools_cli.piv.piv_backend.infilling import apply_infilling
from pivtools_core.config import INFILL_METHODS, WINDOW_TYPES, Config

# (config section, pass key, Config property) for every infill pass block.
INFILL_PASSES = (
    ("infilling", "mid_pass", "infilling_mid_pass"),
    ("infilling", "final_pass", "infilling_final_pass"),
    ("ensemble_infilling", "mid_pass", "ensemble_infilling_mid_pass"),
    ("ensemble_infilling", "final_pass", "ensemble_infilling_final_pass"),
)
FINAL_PASSES = (
    ("infilling", "infilling_final_pass"),
    ("ensemble_infilling", "ensemble_infilling_final_pass"),
)
WINDOW_TYPE_KEYS = (
    ("instantaneous_piv", "window_type"),
    ("ensemble_piv", "ensemble_window_type"),
)


@pytest.fixture
def empty_config(tmp_path: Path) -> Config:
    """A Config built from an empty YAML file (every key falls to its default)."""
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    return Config(str(path))


@pytest.fixture
def template_path(tmp_path: Path) -> Path:
    """Write the CLI default config template and return its path."""
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    return path


# ------------------------------------------------------------------ infilling
def test_allowed_infill_methods_exclude_biharmonic():
    assert "biharmonic" not in INFILL_METHODS
    assert {"nearest", "harmonic"} <= set(INFILL_METHODS)


@pytest.mark.parametrize(("section", "prop"), FINAL_PASSES)
def test_final_pass_default_is_harmonic(empty_config, section, prop):
    assert getattr(empty_config, prop)["method"] == "harmonic"


@pytest.mark.parametrize(("section", "prop"), FINAL_PASSES)
def test_template_final_pass_is_harmonic(template_path, section, prop):
    raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert raw[section]["final_pass"]["method"] == "harmonic"
    assert getattr(Config(str(template_path)), prop)["method"] == "harmonic"


@pytest.mark.parametrize(("section", "pass_key", "prop"), INFILL_PASSES)
def test_biharmonic_raises_naming_key_and_allowed(
    empty_config, section, pass_key, prop
):
    empty_config.data[section] = {pass_key: {"method": "biharmonic"}}
    with pytest.raises(ValueError) as info:
        getattr(empty_config, prop)
    msg = str(info.value)
    assert f"{section}.{pass_key}.method" in msg
    assert "biharmonic" in msg
    for allowed in INFILL_METHODS:
        assert allowed in msg


@pytest.mark.parametrize(("section", "pass_key", "prop"), INFILL_PASSES)
@pytest.mark.parametrize("method", INFILL_METHODS)
def test_allowed_infill_methods_are_returned(
    empty_config, section, pass_key, prop, method
):
    block = {"method": method, "parameters": {}}
    empty_config.data[section] = {pass_key: block}
    enabled = {"enabled": True} if pass_key == "final_pass" else {}
    assert getattr(empty_config, prop) == {**enabled, **block}


@pytest.mark.parametrize(("section", "pass_key", "prop"), INFILL_PASSES)
def test_missing_method_gets_the_pass_default(empty_config, section, pass_key, prop):
    """A block without ``method`` takes the same default as an absent block."""
    empty_config.data[section] = {pass_key: {"enabled": True, "parameters": {}}}
    expected = "harmonic" if pass_key == "final_pass" else "nearest"
    block = getattr(empty_config, prop)
    assert block["method"] == expected
    assert block["enabled"] is True
    assert "method" not in empty_config.data[section][pass_key]  # config data untouched


@pytest.mark.parametrize(("section", "pass_key", "prop"), INFILL_PASSES)
def test_infill_method_names_are_exact(empty_config, section, pass_key, prop):
    empty_config.data[section] = {pass_key: {"method": "Harmonic"}}
    with pytest.raises(ValueError, match=f"{section}.{pass_key}.method"):
        getattr(empty_config, prop)


@pytest.mark.parametrize("ensemble", [False, True])
def test_validate_infilling_names_the_bad_pass(empty_config, ensemble):
    section = "ensemble_infilling" if ensemble else "infilling"
    empty_config.validate_infilling(ensemble=ensemble)
    empty_config.data[section] = {"final_pass": {"method": "biharmonic"}}
    with pytest.raises(ValueError, match=f"{section}.final_pass.method"):
        empty_config.validate_infilling(ensemble=ensemble)


# Particle pair with a known uniform shift (px, x then y): enough valid vectors in every
# pass that "same vectors with and without a key" compares real measurements.
PAIR_SIZE_PX = 128
PAIR_SHIFT_PX = (2.3, -1.4)
PARTICLES_PER_PIXEL = 0.05
PARTICLE_SIGMA_PX = 0.75  # 3 px e^-2 diameter
PARTICLE_PEAK = 1000.0
PAIR_MARGIN_PX = 8.0  # particles seeded beyond the frame so none appear or vanish
# Interior final-pass vectors must recover the shift to this; a uniform shift on clean
# particles is measured to a few hundredths of a pixel.
SHIFT_TOL_PX = 0.1


def _pair(size: int = PAIR_SIZE_PX) -> np.ndarray:
    """(2, H, W) float32 particle pair moved by ``PAIR_SHIFT_PX``, A and B half each way."""
    rng = np.random.default_rng(seed_for(3))
    n = int(PARTICLES_PER_PIXEL * (size + 2 * PAIR_MARGIN_PX) ** 2)
    x = rng.uniform(-PAIR_MARGIN_PX, size + PAIR_MARGIN_PX, n)
    y = rng.uniform(-PAIR_MARGIN_PX, size + PAIR_MARGIN_PX, n)
    amp = rng.uniform(0.75 * PARTICLE_PEAK, PARTICLE_PEAK, n)
    dx, dy = PAIR_SHIFT_PX
    a = render_particles_integrated(
        (size, size), x - dx / 2, y - dy / 2, amp, PARTICLE_SIGMA_PX
    )
    b = render_particles_integrated(
        (size, size), x + dx / 2, y + dy / 2, amp, PARTICLE_SIGMA_PX
    )
    return np.stack([a, b]).astype(np.float32)


@pytest.mark.parametrize("pass_key", ["mid_pass", "final_pass"])
def test_instantaneous_correlator_refuses_biharmonic_before_correlating(
    tmp_path, pass_key
):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )

    config = make_config(tmp_path, _pair())
    config.data["infilling"][pass_key] = {"method": "biharmonic"}
    with pytest.raises(ValueError, match=f"infilling.{pass_key}.method"):
        InstantaneousCorrelatorCPU(config, camera=1)


@pytest.mark.parametrize("pass_key", ["mid_pass", "final_pass"])
def test_ensemble_correlator_refuses_biharmonic_before_correlating(tmp_path, pass_key):
    """The ensemble reads its final-pass infill only at finalize, after every pair
    has accumulated; the correlator must refuse the removed method up front."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU

    config = make_config(tmp_path, _pair())
    config.data["ensemble_piv"] = {"window_size": [[32, 32]], "overlap": [50]}
    config.data["ensemble_infilling"] = {pass_key: {"method": "biharmonic"}}
    with pytest.raises(ValueError, match=f"ensemble_infilling.{pass_key}.method"):
        EnsembleCorrelatorCPU(config, camera=1)


@pytest.mark.parametrize("method", ["biharmonic", "Harmonic", "NEAREST"])
def test_dispatch_rejects_names_config_refuses(method):
    """The dispatcher applies the same exact-name rule as the Config properties."""
    u = np.zeros((5, 5))
    with pytest.raises(ValueError, match=f"Unknown infilling method: '{method}'"):
        apply_infilling(
            u, u, np.zeros((5, 5), bool), {"method": method}, spacing=(1, 1)
        )


def test_dispatch_requires_a_method():
    """Defaults live in the Config properties only, so a block without a method raises."""
    u = np.zeros((5, 5))
    with pytest.raises(ValueError, match="names no 'method'"):
        apply_infilling(
            u, u, np.zeros((5, 5), bool), {"parameters": {}}, spacing=(1, 1)
        )


# ---------------------------------------------------------------- window type
def test_window_types_are_square_and_gaussian():
    assert WINDOW_TYPES == ("square", "gaussian")


@pytest.mark.parametrize(("section", "prop"), WINDOW_TYPE_KEYS)
@pytest.mark.parametrize("name", ["blackman", "gaussiantop", "nonsense"])
def test_removed_window_type_raises_naming_allowed(empty_config, section, prop, name):
    empty_config.data[section] = {"window_type": name}
    with pytest.raises(ValueError) as info:
        getattr(empty_config, prop)
    msg = str(info.value)
    assert f"{section}.window_type" in msg
    assert name in msg
    for allowed in WINDOW_TYPES:
        assert allowed in msg


def test_window_type_defaults(empty_config):
    assert empty_config.window_type == "gaussian"
    assert empty_config.ensemble_window_type == "square"


@pytest.mark.parametrize(("section", "prop"), WINDOW_TYPE_KEYS)
@pytest.mark.parametrize("name", WINDOW_TYPES)
def test_allowed_window_types_are_returned(empty_config, section, prop, name):
    empty_config.data[section] = {"window_type": name}
    assert getattr(empty_config, prop) == name


# ------------------------------------------- predictor_boundary_conditions
def test_template_has_no_predictor_boundary_conditions(template_path):
    raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert "predictor_boundary_conditions" not in raw["instantaneous_piv"]
    assert "predictor_boundary_conditions" not in raw["ensemble_piv"]


def test_old_predictor_boundary_conditions_key_is_ignored(tmp_path):
    """An old config's BC list changes nothing: same vectors as without the key."""
    images = _pair()
    two_pass = {"window_size": [[32, 32], [16, 16]], "overlap": [50, 50], "runs": [2]}
    bcs = [{"y_position": 3, "ux": 0.0, "uy": 0.0, "edge": "bottom"}]
    plain = run_correlator(make_config(tmp_path / "plain", images, two_pass), images)
    with_key = run_correlator(
        make_config(
            tmp_path / "old", images, {**two_pass, "predictor_boundary_conditions": bcs}
        ),
        images,
    )
    for a, b in zip(plain.passes, with_key.passes, strict=True):
        assert np.array_equal(a.ux_mat, b.ux_mat, equal_nan=True)
        assert np.array_equal(a.uy_mat, b.uy_mat, equal_nan=True)
    # The compared vectors are real measurements of the shift, not two equal failures.
    last = plain.passes[-1]
    inner = (slice(2, -2), slice(2, -2))
    assert np.nanmax(np.abs(last.ux_mat[inner] - PAIR_SHIFT_PX[0])) < SHIFT_TOL_PX
    assert np.nanmax(np.abs(last.uy_mat[inner] - PAIR_SHIFT_PX[1])) < SHIFT_TOL_PX
