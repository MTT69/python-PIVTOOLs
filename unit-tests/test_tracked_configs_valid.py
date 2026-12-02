"""Every config.yaml checked into the repository passes the config schema.

The suite loads these files directly (``Config()`` reads the working directory's
``config.yaml``; tests copy ``unit-tests/config.yaml``; the profile configs are
loaded by name), so one that the schema refuses would make those tests fail for
a stale fixture rather than for the behaviour they test.
"""

import fnmatch
import subprocess
from pathlib import Path

import pytest
import yaml

from pivtools_core.config_schema import validate

REPO_ROOT = Path(__file__).resolve().parent.parent

CONFIG_NAME_PATTERN = "config*.yaml"
"""File-name pattern of a PIVTOOLs config; other tracked YAML (pre-commit, CI
workflows, ``.pivraw`` run metadata ``run.yaml``) has other names."""

KNOWN_TRACKED_CONFIGS = (
    "config.yaml",
    "unit-tests/config.yaml",
    "profile/config.yaml",
    "profile/config_iridis_planar.yaml",
)
"""Configs the suite is known to load, so an empty or broken listing fails."""


def _tracked_configs() -> list[str]:
    """Repository-relative paths of every tracked file named like a config."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(
        path
        for path in result.stdout.split("\0")
        if path and fnmatch.fnmatch(Path(path).name, CONFIG_NAME_PATTERN)
    )


TRACKED_CONFIGS = _tracked_configs()


def test_listing_finds_the_configs_the_suite_loads() -> None:
    """The listing is not empty and holds every config the suite is known to load."""
    assert set(KNOWN_TRACKED_CONFIGS) <= set(TRACKED_CONFIGS)


@pytest.mark.parametrize("relative_path", TRACKED_CONFIGS)
def test_tracked_config_passes_the_schema(relative_path: str) -> None:
    """The file validates with no issue."""
    with open(REPO_ROOT / relative_path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)

    issues = validate(doc)

    assert issues == [], "\n".join(str(issue) for issue in issues)
