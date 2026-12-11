"""Real-data tests say loudly whether they ran.

Tests that read the external calibration volume carry the ``real_data`` marker and the
``real_calibration_data`` fixture. ``unit-tests/conftest.py`` decides, from
``PIVTOOLS_CAL_DATA`` alone, what happens to them:

* unset: each one skips with a reason naming the variable, and the terminal summary
  states how many did not run and which variable to set;
* set to a path that is not a directory: the session stops with a usage error;
* set to a directory: they run, and the fixture returns that directory.

A test that requests the fixture without the marker is refused at collection, so the
marker is the one place that says a test needs the volume.

Each case runs the repository's own ``conftest.py`` and ``pyproject.toml`` (where the
marker is registered under ``--strict-markers``) in a scratch project, in a subprocess:
an in-process run would import a second module named ``conftest`` beside this session's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CONFTEST = REPO_ROOT / "unit-tests" / "conftest.py"
REAL_PYPROJECT = REPO_ROOT / "pyproject.toml"
ENV_VAR = "PIVTOOLS_CAL_DATA"

REAL_DATA_TESTS = """
import pytest

@pytest.mark.real_data
def test_reads_volume(real_calibration_data):
    print(f"VOLUME={real_calibration_data}")

@pytest.mark.real_data
def test_reads_volume_too(real_calibration_data):
    assert real_calibration_data.is_dir()

def test_needs_no_volume():
    assert True
"""


@pytest.fixture
def project(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    """A scratch project holding the repository's conftest and pytest settings."""
    pytester.makeconftest(REAL_CONFTEST.read_text(encoding="utf-8"))
    (pytester.path / "pyproject.toml").write_text(
        REAL_PYPROJECT.read_text(encoding="utf-8"), encoding="utf-8"
    )
    # The conftest imports the package; the subprocess finds it through PYTHONPATH.
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    monkeypatch.delenv(ENV_VAR, raising=False)
    return pytester


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "-rs", str(pytester.path), *args
    )


def test_unset_variable_skips_with_reason_naming_it(project):
    project.makepyfile(test_volume=REAL_DATA_TESTS)

    result = _run(project)

    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines([f"SKIPPED*{ENV_VAR}*"])


def test_unset_variable_summary_counts_the_tests_that_did_not_run(project):
    project.makepyfile(test_volume=REAL_DATA_TESTS)

    result = _run(project)

    result.stdout.fnmatch_lines(
        [f"*2 real-data tests did not run*set {ENV_VAR}*calibration data*"]
    )


def test_set_to_missing_path_is_a_usage_error(project, tmp_path, monkeypatch):
    missing = tmp_path / "no_such_volume"
    project.makepyfile(test_volume=REAL_DATA_TESTS)
    monkeypatch.setenv(ENV_VAR, str(missing))

    result = _run(project)

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*{ENV_VAR}*{missing.name}*not a directory*"])


def test_set_to_a_file_is_a_usage_error(project, tmp_path, monkeypatch):
    a_file = tmp_path / "volume.txt"
    a_file.write_text("not a folder", encoding="utf-8")
    project.makepyfile(test_volume=REAL_DATA_TESTS)
    monkeypatch.setenv(ENV_VAR, str(a_file))

    result = _run(project)

    assert result.ret == pytest.ExitCode.USAGE_ERROR


def test_set_to_a_directory_runs_them_against_it(project, tmp_path, monkeypatch):
    volume = tmp_path / "volume"
    volume.mkdir()
    project.makepyfile(test_volume=REAL_DATA_TESTS)
    monkeypatch.setenv(ENV_VAR, str(volume))

    result = _run(project, "-s")

    result.assert_outcomes(passed=3)
    result.stdout.fnmatch_lines([f"*VOLUME={volume}"])
    result.stdout.no_fnmatch_line("*real-data tests did not run*")


def test_fixture_without_marker_is_refused_at_collection(project):
    project.makepyfile(
        test_unmarked="""
def test_forgot_the_marker(real_calibration_data):
    pass
"""
    )

    result = _run(project)

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(
        ["*without the real_data marker*test_forgot_the_marker"]
    )
