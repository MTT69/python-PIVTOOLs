"""Removed options fail loudly when the config is read.

* ``biharmonic`` infill is removed. Harmonic is the final-pass default in both
  pipelines. A config naming ``biharmonic`` is refused when it is read, naming the
  key and the allowed values (the template default was ``biharmonic``, so every
  older config names it), so no correlator is ever handed it.
* The ``blackman`` and ``gaussiantop`` tapers are removed. ``window_type`` is
  refused at read in both pipelines.
* ``predictor_boundary_conditions`` is deleted. The key in an old config is an
  unknown key, refused when the config is read.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.refusals import issues_at_read, write_without

from pivtools_cli.cli import create_default_config
from pivtools_cli.piv.piv_backend.infilling import apply_infilling
from pivtools_core.config import Config
from pivtools_core.config_schema import Issue, defaults_for, template_document
from pivtools_core.config_schema.spec import (
    INFILL_METHODS,
    INFILL_METHODS_REMOVED,
    WARP_KERNELS,
    WARP_KERNELS_REMOVED,
    WINDOW_TYPES,
    WINDOW_TYPES_REMOVED,
)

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
WARP_KERNEL_KEYS = (
    ("instantaneous_piv", "instantaneous_image_warp_interpolation"),
    ("ensemble_piv", "ensemble_image_warp_interpolation"),
)


@pytest.fixture
def template_config(tmp_path: Path) -> Config:
    """A Config of the template: each test sets the one value it is about."""
    return Config(str(make_test_config(tmp_path)))


@pytest.fixture
def template_path(tmp_path: Path) -> Path:
    """Write the CLI default config template and return its path."""
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    return path


def _refused(tmp_path: Path, keys: tuple, value: str) -> Issue:
    """The one issue of the template config with ``value`` at ``keys``, read."""
    refused: object = value
    for key in reversed(keys):
        refused = {key: refused}
    issues = issues_at_read(make_refused_test_config(tmp_path, None, refused))
    assert [issue.path for issue in issues] == [".".join(keys)]
    return issues[0]


INFILL_PASS_KEYS = [p[:2] for p in INFILL_PASSES]
WINDOW_TYPE_SECTIONS = [section for section, _ in WINDOW_TYPE_KEYS]
WARP_KERNEL_SECTIONS = [section for section, _ in WARP_KERNEL_KEYS]


# ------------------------------------------------------------------ infilling
def test_allowed_infill_methods_exclude_biharmonic():
    assert "biharmonic" not in INFILL_METHODS
    assert {"nearest", "harmonic"} <= set(INFILL_METHODS)


@pytest.mark.parametrize(("section", "prop"), FINAL_PASSES)
def test_template_final_pass_is_harmonic(template_path, section, prop):
    raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert raw[section]["final_pass"]["method"] == "harmonic"
    assert getattr(Config(str(template_path)), prop)["method"] == "harmonic"


@pytest.mark.parametrize(("section", "pass_key"), INFILL_PASS_KEYS)
def test_biharmonic_is_refused_at_read_naming_key_and_allowed(
    tmp_path, section, pass_key
):
    issue = _refused(tmp_path, (section, pass_key, "method"), "biharmonic")
    assert "biharmonic" in issue.message
    for allowed in INFILL_METHODS:
        assert allowed in issue.message


@pytest.mark.parametrize(("section", "pass_key"), INFILL_PASS_KEYS)
@pytest.mark.parametrize("method", INFILL_METHODS_REMOVED)
def test_a_removed_infill_method_is_refused_with_the_schema_reason(
    tmp_path, section, pass_key, method
):
    issue = _refused(tmp_path, (section, pass_key, "method"), method)
    assert issue.hint == INFILL_METHODS_REMOVED[method]


@pytest.mark.parametrize(("section", "pass_key"), INFILL_PASS_KEYS)
def test_an_unknown_infill_method_names_no_removed_method(tmp_path, section, pass_key):
    issue = _refused(tmp_path, (section, pass_key, "method"), "nonsense")
    for removed in INFILL_METHODS_REMOVED:
        assert removed not in str(issue)


@pytest.mark.parametrize(("section", "pass_key", "prop"), INFILL_PASSES)
@pytest.mark.parametrize("method", INFILL_METHODS)
def test_allowed_infill_methods_are_returned(
    template_config, section, pass_key, prop, method
):
    enabled = {"enabled": True} if pass_key == "final_pass" else {}
    block = {**enabled, **defaults_for("infill", method)}
    template_config.data[section][pass_key] = block
    assert getattr(template_config, prop) == block


@pytest.mark.parametrize(("section", "pass_key"), [p[:2] for p in INFILL_PASSES])
def test_missing_method_is_refused_at_read(tmp_path, section, pass_key):
    """A pass without ``method`` is refused: no pass default is filled in."""
    issues = issues_at_read(write_without(tmp_path, (section, pass_key, "method")))
    assert f"{section}.{pass_key}.method" in [issue.path for issue in issues]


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


@pytest.mark.parametrize("section", WINDOW_TYPE_SECTIONS)
@pytest.mark.parametrize("name", ["blackman", "gaussiantop", "nonsense"])
def test_removed_window_type_is_refused_at_read_naming_allowed(tmp_path, section, name):
    issue = _refused(tmp_path, (section, "window_type"), name)
    assert name in issue.message
    for allowed in WINDOW_TYPES:
        assert allowed in issue.message


@pytest.mark.parametrize("section", WINDOW_TYPE_SECTIONS)
@pytest.mark.parametrize("name", WINDOW_TYPES_REMOVED)
def test_a_removed_window_type_is_refused_with_the_schema_reason(
    tmp_path, section, name
):
    issue = _refused(tmp_path, (section, "window_type"), name)
    assert issue.hint == WINDOW_TYPES_REMOVED[name]


@pytest.mark.parametrize("section", WINDOW_TYPE_SECTIONS)
def test_an_unknown_window_type_names_no_removed_taper(tmp_path, section):
    issue = _refused(tmp_path, (section, "window_type"), "nonsense")
    for removed in WINDOW_TYPES_REMOVED:
        assert removed not in str(issue)


@pytest.mark.parametrize("section", WARP_KERNEL_SECTIONS)
@pytest.mark.parametrize("name", WARP_KERNELS_REMOVED)
def test_a_removed_warp_kernel_is_refused_with_the_schema_reason(
    tmp_path, section, name
):
    issue = _refused(tmp_path, (section, "image_warp_interpolation"), name)
    assert issue.hint == WARP_KERNELS_REMOVED[name]
    for allowed in WARP_KERNELS:
        assert allowed in issue.message


@pytest.mark.parametrize(
    ("section", "expected"),
    [("instantaneous_piv", "gaussian"), ("ensemble_piv", "square")],
)
def test_window_type_defaults(section, expected):
    assert template_document()[section]["window_type"] == expected


@pytest.mark.parametrize("section", [section for section, _ in WINDOW_TYPE_KEYS])
def test_a_missing_window_type_is_refused_at_read(tmp_path, section):
    issues = issues_at_read(write_without(tmp_path, (section, "window_type")))
    assert [issue.path for issue in issues] == [f"{section}.window_type"]


@pytest.mark.parametrize(("section", "prop"), WINDOW_TYPE_KEYS)
@pytest.mark.parametrize("name", WINDOW_TYPES)
def test_allowed_window_types_are_returned(template_config, section, prop, name):
    template_config.data[section]["window_type"] = name
    assert getattr(template_config, prop) == name


# ------------------------------------------- predictor_boundary_conditions
def test_template_has_no_predictor_boundary_conditions(template_path):
    raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert "predictor_boundary_conditions" not in raw["instantaneous_piv"]
    assert "predictor_boundary_conditions" not in raw["ensemble_piv"]


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
def test_old_predictor_boundary_conditions_key_is_refused(tmp_path, section):
    """An old config's BC list is an unknown key, refused when the config is read."""
    bcs = [{"y_position": 3, "ux": 0.0, "uy": 0.0, "edge": "bottom"}]
    path = make_refused_test_config(
        tmp_path, None, {section: {"predictor_boundary_conditions": bcs}}
    )
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == [
        f"{section}.predictor_boundary_conditions"
    ]
    assert issues[0].message == "unknown key"
