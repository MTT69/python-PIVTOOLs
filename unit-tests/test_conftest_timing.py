"""Timing tests run only where their wall-clock budget means something.

A test carrying the ``timing`` marker asserts a wall-clock budget measured on one
thread. Under pytest-xdist with more than one worker the workers share the CPU, so the
measured time says how busy the machine was, not how fast the code is.
``unit-tests/conftest.py`` therefore:

* runs them in a plain serial run, and under ``-n 1`` (one worker has the CPU alone);
* skips them under ``-n 2`` or more, with a reason naming the worker count and saying
  to run serially, and states in the terminal summary how many did not run.

Each case runs the repository's own ``conftest.py`` and ``pyproject.toml`` (where the
marker is registered under ``--strict-markers``) in a scratch project, in a subprocess,
for the reason given in ``test_conftest_real_data.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CONFTEST = REPO_ROOT / "unit-tests" / "conftest.py"
REAL_PYPROJECT = REPO_ROOT / "pyproject.toml"

# The ``-n`` cases need pytest-xdist in this interpreter (the subprocess runs the same
# one). The package does not declare it, so an environment without it cannot run them;
# they skip saying so rather than fail on pytest's "unrecognized arguments: -n".
needs_xdist = pytest.mark.skipif(
    importlib.util.find_spec("xdist") is None,
    reason="pytest-xdist is not installed in this interpreter; the -n cases need it",
)

TIMING_TESTS = """
import pytest

@pytest.mark.timing
def test_within_budget():
    print("TIMED")

@pytest.mark.timing
def test_within_budget_too():
    assert True

def test_untimed():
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
    project_tests = pytester.makepyfile(test_timed=TIMING_TESTS)
    assert project_tests.is_file()
    return pytester


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "-rs", str(pytester.path), *args
    )


def test_a_serial_run_runs_them(project):
    result = _run(project, "-s")

    result.assert_outcomes(passed=3)
    result.stdout.fnmatch_lines(["*TIMED*"])
    result.stdout.no_fnmatch_line("*timing tests did not run*")


@needs_xdist
def test_a_single_xdist_worker_runs_them(project):
    result = _run(project, "-n", "1")

    result.assert_outcomes(passed=3)


@needs_xdist
def test_several_xdist_workers_skip_them_saying_why(project):
    result = _run(project, "-n", "2")

    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(["SKIPPED*2 xdist workers share the CPU*serially*"])


@needs_xdist
def test_several_xdist_workers_summary_counts_the_tests_that_did_not_run(project):
    result = _run(project, "-n", "2")

    result.stdout.fnmatch_lines(["*2 timing tests did not run*run them serially*"])
