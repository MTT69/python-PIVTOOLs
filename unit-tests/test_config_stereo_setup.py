"""Config.is_stereo_setup — which ``calibration.active`` values mean stereo data.

Statistics, plotting, the video maker, merging and transforms branch on this property, so
every stereo method the GUI can make active must be recognised, including stepped stereo.
"""

from __future__ import annotations

import pytest
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.refusals import issues_at_read, write_without

from pivtools_cli.cli import create_default_config
from pivtools_core.config import Config

# The values the GUI "Set as Active" buttons write (gui/src/components/setup/Calibration.tsx).
STEREO_METHODS = ("stereo_dotboard", "stereo_charuco", "stereo_stepped")
MONO_METHODS = ("dotboard", "charuco", "scale_factor")


def _config_with_active(tmp_path, active: str) -> Config:
    """The template config with ``calibration.active`` set to a valid method id."""
    return Config(
        path=str(make_test_config(tmp_path, {"calibration": {"active": active}}))
    )


@pytest.mark.parametrize("active", STEREO_METHODS)
def test_stereo_methods_are_stereo(tmp_path, active):
    assert _config_with_active(tmp_path, active).is_stereo_setup


@pytest.mark.parametrize("active", MONO_METHODS)
def test_mono_methods_are_not_stereo(tmp_path, active):
    assert not _config_with_active(tmp_path, active).is_stereo_setup


def test_cli_template_names_gui_active_values(tmp_path):
    """The template comment lists the active values the GUI writes, not stale spellings."""
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    text = path.read_text(encoding="utf-8")
    assert "stereo_stepped" in text
    assert "stepped_stereo" not in text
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


@pytest.mark.parametrize("active", ["stereo_charcuo", "stepped_stereo", "stepped"])
def test_unknown_active_raises(tmp_path, active):
    """A misspelt or retired id is refused at read naming the methods, not read as mono."""
    path = make_refused_test_config(tmp_path, None, {"calibration": {"active": active}})
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == ["calibration.active"]
    assert all(method in issues[0].message for method in STEREO_METHODS + MONO_METHODS)
