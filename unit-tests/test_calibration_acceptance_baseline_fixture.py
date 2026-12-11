"""The frozen production baseline is complete and consistent with itself.

``fixtures/calibration_acceptance_baseline.json`` holds the hold-out error of the old
production dot detection on the real acceptance sets, measured once before that
detection was replaced. The acceptance tests compare the new detector against it, so a
hand edit or a partial regeneration must not pass unnoticed: every set median has to
follow from the per-view numbers stored beside it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "calibration_acceptance_baseline.json"
)
# The data volume's andre: 3 projects x 2 cameras; zefanya 2 cameras; bailey_calibration
# 2 cameras; merle 3 cameras.
EXPECTED_SETS = {
    "andre_x-50_c1",
    "andre_x-50_c2",
    "andre_x0_2_c1",
    "andre_x0_2_c2",
    "andre_x25_c1",
    "andre_x25_c2",
    "zefanya_c1",
    "zefanya_c2",
    "bailey_c1",
    "bailey_c2",
    "merle_c1",
    "merle_c2",
    "merle_c3",
}
FOLDS = ("random", "blocked")
MODELS = ("planar", "cubic")


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_baseline_names_its_code_and_covers_every_acceptance_set(baseline):
    assert baseline["schema_version"] == 1
    assert re.fullmatch(r"[0-9a-f]{40}", baseline["production_commit"])
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", baseline["date"])
    assert baseline["versions"]["opencv"]
    assert set(baseline["sets"]) == EXPECTED_SETS
    assert {v["set"] for v in baseline["views"].values()} == EXPECTED_SETS


def test_set_medians_follow_from_the_stored_views(baseline):
    for name, entry in baseline["sets"].items():
        members = [v for v in baseline["views"].values() if v["set"] == name]
        ok = [v for v in members if v["status"] == "ok"]
        assert entry["n_views"] == len(members), name
        assert entry["n_refused"] == len(members) - len(ok), name
        assert all(v["holdout"] is None for v in members if v["status"] != "ok"), name
        for folds in FOLDS:
            for model in MODELS:
                values = [
                    v["holdout"][folds][model]["rms_px"]
                    for v in ok
                    if v["holdout"][folds][model] is not None
                ]
                stored = entry[f"holdout_{folds}_rms_px_median"][model]
                if values:
                    assert stored == pytest.approx(float(np.median(values)), abs=0)
                else:
                    assert stored is None, (name, folds, model)


def test_every_set_has_a_planar_baseline(baseline):
    """The acceptance comparison needs a planar number on every set."""
    for name, entry in baseline["sets"].items():
        assert entry["holdout_random_rms_px_median"]["planar"] is not None, name
