"""The between-site fiducial search (`fiducials._between_site_marks`) labels a stepped board exactly as before its
speed-up, and runs fewer isolation tests to do it.

The answers before the change are pinned in `fixtures/between_site_golden.npz` (made by
`fixtures/between_site_golden.py` on python f2879247). On the Mac the new search gives the same bytes; positions are
compared to machine precision so another machine's rounding of the same arithmetic does not fail the test.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from fixtures import between_site_golden as G
from fixtures.figure_dir import debug_figure_dir

# Machine precision for a dot position compared with its golden, relative to the largest coordinate: a few thousand
# float64 ulps, room for another machine's rounding and none for a dot that moved.
MACHINE_RTOL = 1e-12


@pytest.fixture(scope="module")
def answers():
    """{view: (detector answer, isolation tests run)}, each view detected once for the module."""
    return {name: G.detect(view) for name, view in G.VIEWS.items()}


@pytest.fixture(scope="module")
def golden():
    with np.load(G.GOLDEN) as g:
        return {k: g[k] for k in g.files}


@pytest.mark.parametrize("name", list(G.VIEWS))
def test_a_stepped_board_is_labelled_exactly_as_before_the_faster_search(
    name, answers, golden
):
    det, _ = answers[name]
    want = {
        k.split("/", 1)[1]: v for k, v in golden.items() if k.startswith(f"{name}/")
    }

    assert det.status == str(want["status"]), det.reason
    assert det.anchored == bool(want["anchored"])
    assert G.between_site_text(det) == str(want["between_site"])
    for field in ("index", "lattice", "level"):
        got = np.asarray(getattr(det, field))
        assert got.dtype == want[field].dtype, field
        np.testing.assert_array_equal(got, want[field], err_msg=field)
    assert det.points_px.dtype == want["points_px"].dtype
    assert det.points_px.shape == want["points_px"].shape
    scale = float(np.max(np.abs(want["points_px"])))
    np.testing.assert_allclose(
        det.points_px, want["points_px"], rtol=0.0, atol=MACHINE_RTOL * scale
    )


def test_the_search_runs_fewer_isolation_tests_than_before(
    answers, golden, make_figures
):
    """Counted through a wrapper around `_is_isolated_blob`, the speed property without a clock: the box pre-check
    skips half-sites with no pixel bright (or dark) enough for a mark, and nearest-first stops at the first isolated
    candidate."""
    before = {name: int(golden[f"{name}/isolation_tests"]) for name in G.VIEWS}
    now = {name: calls for name, (_, calls) in answers.items()}
    if make_figures:
        _figure(before, now)
    for name in G.VIEWS:
        assert now[name] < before[name], (
            f"{name}: {now[name]} isolation tests, {before[name]} before"
        )


def _figure(before: dict[str, int], now: dict[str, int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(before)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        x - 0.2,
        [before[n] for n in names],
        0.4,
        label="before (pinned, python f2879247)",
    )
    ax.bar(
        x + 0.2,
        [now[n] for n in names],
        0.4,
        label="now (box pre-check, nearest first)",
    )
    ax.set_xticks(x, [n.replace("_", " ") for n in names], rotation=15)
    ax.set_xlabel("rendered view (1800 x 1700 px, seed 3)")
    ax.set_ylabel("isolation tests run per detection (count)")
    ax.set_title(
        "Between-site fiducial search: isolation tests per view, before and after the speed-up"
    )
    ax.set_ylim(0, 1.4 * max(before.values()))  # headroom so the legend clears the bars
    ax.legend(loc="upper center", ncols=2)
    fig.tight_layout()
    path = (
        debug_figure_dir()
        / f"{date.today().isoformat()}-between-site-search-isolation-tests.png"
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure: {path}")
