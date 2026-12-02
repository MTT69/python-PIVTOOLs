"""Config.is_stereo_setup — which ``calibration.active`` values mean stereo data.

Statistics, plotting, the video maker, merging and transforms branch on this property.
``calibration.active`` is ``planar``, ``stereo`` or ``scale_factor``; only ``stereo``
makes the setup stereo, whatever board the calibration used.
"""

from __future__ import annotations

import pytest
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.refusals import issues_at_read, write_without

from pivtools_cli.cli import create_default_config
from pivtools_core.config import Config
from pivtools_core.config_schema.spec import (
    CALIBRATION_ACTIVE_METHODS,
    STEREO_CALIBRATION_METHOD,
)

# The values the GUI "Set as Active" buttons write.
STEREO_METHODS = ("stereo",)
MONO_METHODS = ("planar", "scale_factor")


def _config_with_active(tmp_path, active: str) -> Config:
    """The template config with ``calibration.active`` set to a valid method id."""
    return Config(
        path=str(make_test_config(tmp_path, {"calibration": {"active": active}}))
    )


def test_the_methods_are_the_three_tabs():
    assert set(CALIBRATION_ACTIVE_METHODS) == set(STEREO_METHODS + MONO_METHODS)
    assert STEREO_CALIBRATION_METHOD == "stereo"


@pytest.mark.parametrize("active", STEREO_METHODS)
def test_stereo_methods_are_stereo(tmp_path, active):
    assert _config_with_active(tmp_path, active).is_stereo_setup


@pytest.mark.parametrize("active", MONO_METHODS)
def test_mono_methods_are_not_stereo(tmp_path, active):
    assert not _config_with_active(tmp_path, active).is_stereo_setup


def test_cli_template_names_gui_active_values(tmp_path):
    """The template comment lists the active values the GUI writes, not old ids."""
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    text = path.read_text(encoding="utf-8")
    for old in ("stereo_stepped", "stereo_dotboard", "stereo_charuco"):
        assert old not in text
    for method in STEREO_METHODS + MONO_METHODS:
        assert method in text


def test_missing_active_raises(tmp_path):
    """``calibration.active`` is required: a config without a method is refused at
    read, so no default method is guessed for downstream stereo/mono branching."""
    issues = issues_at_read(write_without(tmp_path, ("calibration", "active")))
    assert [issue.path for issue in issues] == ["calibration.active"]


@pytest.mark.parametrize("active", ["", "  "], ids=["empty", "blank"])
def test_blank_active_raises(tmp_path, active):
    """A blank method is refused at read like a missing one."""
    path = make_refused_test_config(tmp_path, None, {"calibration": {"active": active}})
    assert [issue.path for issue in issues_at_read(path)] == ["calibration.active"]


@pytest.mark.parametrize("active", ["stereo_charcuo", "stepped", "plannar"])
def test_unknown_active_raises(tmp_path, active):
    """A misspelt id is refused at read naming the methods, not read as mono."""
    path = make_refused_test_config(tmp_path, None, {"calibration": {"active": active}})
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == ["calibration.active"]
    assert all(method in issues[0].message for method in STEREO_METHODS + MONO_METHODS)


@pytest.mark.parametrize(
    "old, new",
    [
        ("dotboard", "planar"),
        ("charuco", "planar"),
        ("stereo_dotboard", "stereo"),
        ("stereo_charuco", "stereo"),
        ("stereo_stepped", "stereo"),
    ],
)
def test_an_old_active_id_is_refused_with_its_new_name(tmp_path, old, new):
    """The board is now in the calibration source's settings.yaml, so the active id
    names only the method; the hint says which one replaces the old id."""
    path = make_refused_test_config(tmp_path, None, {"calibration": {"active": old}})
    (issue,) = issues_at_read(path)
    assert issue.path == "calibration.active"
    assert f"'{new}'" in issue.hint
    assert "settings.yaml" in issue.hint
