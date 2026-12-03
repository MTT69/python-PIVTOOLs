"""The tests' hold-out ruler gives the dot-detection benchmark's own numbers.

``holdout_scorer.py`` is the acceptance tests' copy of the benchmark's hold-out ruler, so
continuous integration needs no research code. ``fixtures/holdout_scorer_proof.json``
holds three real views' detections (points, board index and lattice, in detector order)
and the numbers the benchmark ruler gave on them: a stepped view with two lattices, a
flat view with the cubic number, and a clicked flat view too small for the cubic term.
The copy must reproduce every number exactly, so a hold-out number in the acceptance
tests means what the frozen production baseline's numbers mean.
"""

from __future__ import annotations

import json
from pathlib import Path

import holdout_scorer as HS
import numpy as np
import pytest

PROOF = Path(__file__).resolve().parent / "fixtures" / "holdout_scorer_proof.json"
VIEWS = json.loads(PROOF.read_text(encoding="utf-8"))["views"]


@pytest.mark.parametrize("view_id", sorted(VIEWS))
def test_copy_reproduces_the_benchmark_ruler_exactly(view_id):
    view = VIEWS[view_id]

    got = HS.holdout_errors(
        np.array(view["points_px"]),
        np.array(view["index"]),
        np.array(view["lattice"]),
        tuple(view["image_shape"]),
    )

    want = view["benchmark"]
    for key in ("n_dots", "n_used", "n_far"):
        assert got[key] == want[key], key
    for folds in HS.FOLD_SCHEMES:
        for model in HS.MODELS:
            assert got[folds][model] == want[folds][model], (folds, model)


def test_the_proof_covers_two_lattices_and_a_view_without_the_cubic_number():
    lattices = {len(set(v["lattice"])) for v in VIEWS.values()}
    cubic_missing = [
        v for v in VIEWS.values() if v["benchmark"]["random"]["cubic"] is None
    ]
    assert len(VIEWS) == 3
    assert lattices == {1, 2}
    assert len(cubic_missing) == 1
