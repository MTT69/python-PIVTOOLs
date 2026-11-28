"""Image-warp kernel names: ``cubic``, ``lanczos3`` and ``lanczos4``.

* Lanczos-4 is the template value in both pipelines, and a config without the key is
  refused when it is read.
* A name outside the three is refused when the config is read, naming the key and
  the allowed values, so no correlator is handed it. This covers the removed bare
  ``lanczos`` (now ``lanczos3``) and the never-merged B-spline names.
* Both correlators map the name to the C ``interp_mode`` through one table, so an
  unmapped name cannot silently run another kernel. The ensemble noise floor has a
  tap model for every name.
"""

from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.refusals import issues_at_read, write_without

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
def template_config(tmp_path: Path) -> Config:
    """A Config of the template: each test sets the one value it is about."""
    return Config(str(make_test_config(tmp_path)))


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


@pytest.mark.parametrize("section", [section for section, _ in WARP_KEYS])
def test_a_missing_kernel_is_refused_at_read(tmp_path, section):
    path = write_without(tmp_path, (section, "image_warp_interpolation"))
    assert [issue.path for issue in issues_at_read(path)] == [
        f"{section}.image_warp_interpolation"
    ]


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
def test_template_default_is_lanczos4(tmp_path, section, prop):
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw[section]["image_warp_interpolation"] == "lanczos4"
    assert getattr(Config(str(path)), prop) == "lanczos4"


@pytest.mark.parametrize(("section", "prop"), WARP_KEYS)
@pytest.mark.parametrize("name", list(C_MODES))
def test_allowed_names_are_returned(template_config, section, prop, name):
    template_config.data[section]["image_warp_interpolation"] = name
    assert getattr(template_config, prop) == name


@pytest.mark.parametrize("section", [section for section, _ in WARP_KEYS])
@pytest.mark.parametrize("name", ["lanczos", "bspline5", "bspline"])
def test_removed_or_unknown_name_is_refused_at_read_naming_key_and_allowed(
    tmp_path, section, name
):
    path = make_refused_test_config(
        tmp_path, None, {section: {"image_warp_interpolation": name}}
    )
    [issue] = issues_at_read(path)
    assert issue.path == f"{section}.image_warp_interpolation"
    assert f"'{name}'" in issue.message
    for allowed in C_MODES:
        assert allowed in issue.message


def test_noise_floor_models_every_kernel():
    """The ensemble k-space floor is built from the warp kernel's taps; every name a
    config may hold has a tap model."""
    assert set(KERNEL_TAPS) == set(C_MODES)
