"""Image-warp kernel names: ``cubic``, ``lanczos3`` and ``lanczos4``.

* Lanczos-4 is the default in both pipelines (Config property and CLI template).
* A name outside the three raises when the config is read, naming the key and the
  allowed values. This covers the removed bare ``lanczos`` (now ``lanczos3``) and the
  never-merged B-spline names.
* Both correlators map the name to the C ``interp_mode`` through one table, so an
  unmapped name cannot silently run another kernel. The ensemble noise floor has a
  tap model for every name.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from corrplane_debug_utils import make_config

from pivtools_cli.cli import create_default_config
from pivtools_cli.piv.piv_backend.kspace_floor_psd import KERNEL_TAPS
from pivtools_core.config import WARP_KERNEL_MODES, Config, warp_kernel_mode

# (config section, Config property)
WARP_KEYS = (
    ("instantaneous_piv", "instantaneous_image_warp_interpolation"),
    ("ensemble_piv", "ensemble_image_warp_interpolation"),
)
# The C interp_mode of each kernel (fused_warp.h).
C_MODES = {"cubic": 0, "lanczos3": 1, "lanczos4": 2}


@pytest.fixture
def empty_config(tmp_path: Path) -> Config:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    return Config(str(path))


def test_names_map_to_the_c_modes():
    assert WARP_KERNEL_MODES == C_MODES
    for name, mode in C_MODES.items():
        assert warp_kernel_mode(name) == mode


@pytest.mark.parametrize("name", ["lanczos", "bspline5", "bspline", "Lanczos4", ""])
def test_unknown_name_has_no_mode(name):
    with pytest.raises(ValueError) as info:
        warp_kernel_mode(name)
    for allowed in C_MODES:
        assert allowed in str(info.value)


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
def test_default_is_lanczos4(empty_config, section, prop):
    assert getattr(empty_config, prop) == "lanczos4"


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
def test_template_default_is_lanczos4(tmp_path, section, prop):
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw[section]["image_warp_interpolation"] == "lanczos4"
    assert getattr(Config(str(path)), prop) == "lanczos4"


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
@pytest.mark.parametrize("name", list(C_MODES))
def test_allowed_names_are_returned(empty_config, section, prop, name):
    empty_config.data[section] = {"image_warp_interpolation": name}
    assert getattr(empty_config, prop) == name


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
@pytest.mark.parametrize("name", ["lanczos", "bspline5", "bspline", "LANCZOS3"])
def test_removed_or_unknown_name_raises_naming_key_and_allowed(
    empty_config, section, prop, name
):
    empty_config.data[section] = {"image_warp_interpolation": name}
    with pytest.raises(ValueError) as info:
        getattr(empty_config, prop)
    msg = str(info.value)
    assert f"{section}.image_warp_interpolation" in msg
    assert f"'{name}'" in msg
    for allowed in C_MODES:
        assert allowed in msg


def test_noise_floor_models_every_kernel():
    """The ensemble k-space floor is built from the warp kernel's taps; every name a
    config may hold has a tap model."""
    assert set(KERNEL_TAPS) == set(C_MODES)


def _pair(size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(5)
    img = rng.random((size, size)).astype(np.float32) * 1000.0
    return np.stack([img, np.roll(img, 2, axis=1)])


def test_instantaneous_correlator_refuses_bare_lanczos(tmp_path):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )

    config = make_config(tmp_path, _pair())
    config.data["instantaneous_piv"]["image_warp_interpolation"] = "lanczos"
    with pytest.raises(ValueError, match="instantaneous_piv.image_warp_interpolation"):
        InstantaneousCorrelatorCPU(config, camera=1)


def test_ensemble_correlator_refuses_bare_lanczos(tmp_path):
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU

    config = make_config(tmp_path, _pair())
    config.data["ensemble_piv"] = {
        "window_size": [[32, 32]],
        "overlap": [50],
        "image_warp_interpolation": "lanczos",
    }
    with pytest.raises(ValueError, match="ensemble_piv.image_warp_interpolation"):
        EnsembleCorrelatorCPU(config, camera=1)
