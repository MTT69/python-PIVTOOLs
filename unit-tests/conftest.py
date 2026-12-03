"""
Pytest configuration for PIVTOOLs unit tests.
"""

import os
import sys
from pathlib import Path

import pytest

# Add parent directory to sys.path so production code can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pytest_addoption(parser):
    """Register custom CLI options."""
    parser.addoption(
        "--make-figures",
        action="store_true",
        default=False,
        help="Generate diagnostic figures from tests into unit-tests/test_output/",
    )


@pytest.fixture(autouse=True)
def no_cached_config():
    """Clear the shared Config (``pivtools_core.config.get_config``'s cache) before
    and after every test, so no test is served a Config another test read, from
    another folder or changed in memory, and none leaks into the next."""
    import pivtools_core.config as config_module

    config_module._CONFIG = None
    yield
    config_module._CONFIG = None


@pytest.fixture
def make_figures(request):
    """Return True when --make-figures was passed on the CLI."""
    return request.config.getoption("--make-figures")


@pytest.fixture
def single_opencv_thread():
    """Run OpenCV on one thread for the test, then restore the previous thread count.

    OpenCV >= 4.14 solves calibrations with a parallel Jacobian, so the same call can
    end slightly apart run to run (about 1e-6 px in RMS, 1e-8 in a rotation entry), and
    a few tests on noise-free synthetics sit right at that jitter. One thread makes the
    solve deterministic. A test that uses this says in its docstring, with the measured
    numbers, what the jitter did to it.
    """
    import cv2

    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


@pytest.fixture
def output_dir():
    """Return (and create) the test output directory."""
    d = Path(__file__).resolve().parent / "test_output"
    d.mkdir(exist_ok=True)
    return d


# The external calibration volume (read-only). Its location comes from this variable
# only, with no default mount, so a machine without the volume says so instead of
# guessing a path.
REAL_CALIBRATION_DATA_ENV = "PIVTOOLS_CAL_DATA"
REAL_DATA_MARKER = "real_data"
REAL_CALIBRATION_FIXTURE = "real_calibration_data"
_REAL_DATA_ROOT = pytest.StashKey[Path | None]()

# Tests asserting a single-thread wall-clock budget. With two or more xdist workers the
# workers share the CPU, so the time measured says how loaded the machine was, not how
# fast the code is. One worker has the CPU to itself, as a serial run does.
TIMING_MARKER = "timing"
SHARED_CPU_WORKERS = 2


def _real_data_root_from_env() -> Path | None:
    """The volume named by ``$PIVTOOLS_CAL_DATA``, or None when it is unset or empty.

    Raises ``pytest.UsageError`` when the variable names something that is not a
    directory. Setting the variable says the data is there, so its absence is a
    set-up fault, not a reason to skip.
    """
    value = os.environ.get(REAL_CALIBRATION_DATA_ENV, "")
    if not value:
        return None
    root = Path(value)
    if not root.is_dir():
        raise pytest.UsageError(
            f"{REAL_CALIBRATION_DATA_ENV} is set to {root}, which is not a directory. "
            "Point it at the calibration data folder, or unset it to skip the "
            "real-data tests."
        )
    return root


def pytest_configure(config):
    """Resolve the real-data volume once, at session start."""
    config.stash[_REAL_DATA_ROOT] = _real_data_root_from_env()


def pytest_collection_modifyitems(config, items):
    """Apply the real-data rules, and skip timing tests on a shared CPU."""
    _skip_timing_tests_on_a_shared_cpu(config, items)
    _apply_real_data_rules(config, items)


def _xdist_worker_count(config) -> int:
    """How many xdist workers this session runs, 0 outside xdist.

    Collection runs on the workers, whose config carries ``workerinput`` (set by
    pytest-xdist on every worker, with the session's ``workercount``).
    """
    workerinput = getattr(config, "workerinput", None)
    if workerinput is None:
        return 0
    return int(workerinput["workercount"])


def _skip_timing_tests_on_a_shared_cpu(config, items) -> None:
    """Skip ``timing`` tests when two or more xdist workers share the CPU."""
    workers = _xdist_worker_count(config)
    if workers < SHARED_CPU_WORKERS:
        return
    skip = pytest.mark.skip(
        reason=f"a single-thread time budget means nothing while {workers} xdist "
        "workers share the CPU, so it is measured only serially (without -n)"
    )
    for item in items:
        if item.get_closest_marker(TIMING_MARKER) is not None:
            item.add_marker(skip)


def _apply_real_data_rules(config, items) -> None:
    """Refuse unmarked users of the volume, and skip marked tests when it is unset."""
    unmarked = [
        item.nodeid
        for item in items
        if REAL_CALIBRATION_FIXTURE in getattr(item, "fixturenames", ())
        and item.get_closest_marker(REAL_DATA_MARKER) is None
    ]
    if unmarked:
        raise pytest.UsageError(
            f"these tests request {REAL_CALIBRATION_FIXTURE} without the "
            f"{REAL_DATA_MARKER} marker (add @pytest.mark.{REAL_DATA_MARKER}): "
            + ", ".join(unmarked)
        )
    if config.stash[_REAL_DATA_ROOT] is not None:
        return
    skip = pytest.mark.skip(
        reason=f"real calibration data not configured: set {REAL_CALIBRATION_DATA_ENV} "
        "to the calibration data folder"
    )
    for item in items:
        if item.get_closest_marker(REAL_DATA_MARKER) is not None:
            item.add_marker(skip)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """State how many marked tests were skipped, and what would run them.

    Counts skipped reports carrying each marker, so it also counts the tests that ran
    on xdist workers (their reports carry the item's keywords).
    """
    _report_real_data_skips(terminalreporter, config)
    _report_timing_skips(terminalreporter)


def _report_timing_skips(terminalreporter) -> None:
    """State how many timing tests did not run because xdist workers shared the CPU."""
    n_skipped = sum(
        TIMING_MARKER in report.keywords
        for report in terminalreporter.stats.get("skipped", [])
    )
    if n_skipped == 0:
        return
    noun = "test" if n_skipped == 1 else "tests"
    terminalreporter.section("timing", sep="=", yellow=True)
    terminalreporter.write_line(
        f"{n_skipped} timing {noun} did not run because the xdist workers share the "
        "CPU, so run them serially (without -n) to measure their budgets.",
        yellow=True,
    )


def _report_real_data_skips(terminalreporter, config) -> None:
    """State how many real-data tests did not run because the volume is not set."""
    if config.stash[_REAL_DATA_ROOT] is not None:
        return
    n_skipped = sum(
        REAL_DATA_MARKER in report.keywords
        for report in terminalreporter.stats.get("skipped", [])
    )
    if n_skipped == 0:
        return
    noun = "test" if n_skipped == 1 else "tests"
    terminalreporter.section("real data", sep="=", yellow=True)
    terminalreporter.write_line(
        f"{n_skipped} real-data {noun} did not run: set {REAL_CALIBRATION_DATA_ENV} "
        "to the calibration data folder to run them.",
        yellow=True,
    )


@pytest.fixture(scope="session")
def real_calibration_data(pytestconfig) -> Path:
    """Root of the external real-calibration data set (read-only).

    Only tests marked ``real_data`` may request it, and they are skipped before it
    runs when ``$PIVTOOLS_CAL_DATA`` is unset. Tests must never write into the
    volume; copy what they need to ``tmp_path``.
    """
    root = pytestconfig.stash[_REAL_DATA_ROOT]
    assert root is not None, "real_data tests are skipped when the volume is not set"
    return root
