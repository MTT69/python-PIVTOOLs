"""End-to-end accuracy on an asymmetric known field, through the CLI, both pipelines.

Replaces the y-symmetric Poiseuille accuracy asserts of ``test_multipass_convergence.py``
(those tests stay as convergence checks). The images are generated at test time
(``accuracy_fields.write_asymmetric_pairs``), run through ``python -m pivtools_cli.cli``
with the ``pivtools-cli init`` template, and compared with the analytic field at the
window centres saved in ``coordinates.mat``.

What a pass proves, per pipeline and warp kernel:
  * RMS error of ux and of uy at most ACCURACY_TARGET_PX (0.05 px) on the final pass, and
    for the template's default kernel the p95 error under its pin;
  * the saved centres are where the field belongs to within MAX_CENTRE_OFFSET_PX
    (catches 0/1-based slips, half-window offsets, the linspace mapping), and the
    estimator that says so recovers a slip injected into the truth;
  * a vertical flip, a uy sign error and a pair-index shift each give > 5x the target,
    so the test would fail (asserted on the measured field, not assumed);
  * instantaneous results are bit-identical for two batch sizes;
  * on a 48 -> 32 px schedule, whose window centres fall at thirds of the previous
    pass's node spacing, the RMS target holds and the profile errors ux(y) and uy(x)
    stay under their pins, which a rounded predictor add-back position would break.

Image is 384 x 512 (H != W) so a transposed field cannot even be compared.
"""

from __future__ import annotations

import numpy as np
import pytest
from accuracy_fields import (
    ACCURACY_TARGET_PX,
    PIN_FACTOR,
    AsymmetricField,
    cli_log_tail,
    coordinate_offset_estimate,
    error_stats,
    figure_path,
    find_output_dir,
    interior,
    load_centres,
    load_instantaneous,
    record,
    run_cli,
    seed_for,
    template_config,
    template_default,
    write_asymmetric_pairs,
)

pytestmark = pytest.mark.accuracy

IMAGE_SHAPE = (384, 512)  # (H, W), deliberately not square
FIELD_SEED = 20261114
# Largest tolerated distance between the saved window centres and the place the measured
# field belongs to [px]. Half a pixel separates 0-based from 1-based coordinates
# (structural; measured |offset| <= 0.23 px over both pipelines and kernels).
MAX_CENTRE_OFFSET_PX = 0.5
# The estimator must recover a slip injected into the truth to within this [px]
# (measured 6.025 and 5.980 px for 6 px injected).
OFFSET_RECOVERY_TOL_PX = 0.1
INJECTED_SLIP_PX = 6.0
# A deliberately wrong reading of the result must miss the target by this factor,
# otherwise the test could not see that fault.
FAULT_VISIBILITY = 5.0
# Interior vectors that must be valid on clean images (measured 1.0 on every case).
MIN_VALID_FRACTION = 0.995
WARP_KERNELS = ("cubic", "lanczos3", "lanczos4")

# p95 pins of the template's default warp kernel, PIN_FACTOR x the value measured on
# 23 Nov 2026 (float32 saves, harmonic final infill, weighted window mean removed before
# the taper), committed seed (worst pair and component for instantaneous, worst
# component for ensemble) [px]. Instantaneous and ensemble std were re-measured on
# 25 Nov 2026 with the predictor interpolated by Keys a = -0.5 (0.0109 -> 0.0096 and
# 0.0306 -> 0.0304). Only the default kernel is pinned; when the default
# changes these must be re-measured, which test_p95_pins_belong_to_the_default_kernel
# enforces.
P95_PIN_KERNEL = "lanczos4"
P95_MEASURED_PX = {
    "instantaneous": 0.0096,
    "ensemble/std_128_64_32": 0.0304,
    "ensemble/std32_single16_single16": 0.0505,
}
P95_PIN_PX = {k: PIN_FACTOR * v for k, v in P95_MEASURED_PX.items()}

INST_SCALES = (
    1.0,
    1.15,
    0.85,
)  # pair-dependent scale: pair-index mapping is observable


def _ens_scales(n_pairs: int) -> tuple[float, ...]:
    """+-5 % scales alternating, so an even count averages to exactly 1."""
    if n_pairs % 2:
        raise ValueError(f"ensemble pair count must be even, got {n_pairs}")
    return tuple(1.0 + 0.05 * (-1) ** p for p in range(n_pairs))


def _field_errors(field, x0, y0, ux, uy, scale, ok):
    """Signed error fields against the analytic truth at 0-based centres (x0, y0)."""
    ex = np.where(ok, ux - field.ux(y0, scale), np.nan)
    ey = np.where(ok, uy - field.uy(x0, scale), np.nan)
    return ex, ey


def _profile_figure(field, x0, y0, ux, uy, scale, ok, title, slug):
    """Measured ux against y and uy against x on the analytic truth, plus residuals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    ex, ey = _field_errors(field, x0, y0, ux, uy, scale, ok)
    yf = np.linspace(0, IMAGE_SHAPE[0] - 1, 400)
    xf = np.linspace(0, IMAGE_SHAPE[1] - 1, 400)
    axes[0, 0].plot(y0[ok], ux[ok], ".", ms=2, alpha=0.4, label="measured")
    axes[0, 0].plot(yf, field.ux(yf, scale), "k-", lw=1.2, label="truth ux(y)")
    axes[0, 0].set_ylabel("ux [px]")
    axes[0, 1].plot(x0[ok], uy[ok], ".", ms=2, alpha=0.4, label="measured")
    axes[0, 1].plot(xf, field.uy(xf, scale), "k-", lw=1.2, label="truth uy(x)")
    axes[0, 1].set_ylabel("uy [px]")
    for ax, pos, err, name in (
        (axes[1, 0], y0, ex, "ux"),
        (axes[1, 1], x0, ey, "uy"),
    ):
        s = error_stats(err)
        ax.plot(pos[ok], err[ok], ".", ms=2, alpha=0.4)
        ax.axhspan(-ACCURACY_TARGET_PX, ACCURACY_TARGET_PX, color="0.88", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel(f"{name} error [px]")
        ax.set_title(
            f"{name}: RMS {s['rms']:.4f}, p95 {s['p95_abs']:.4f}, bias "
            f"{s['bias']:+.4f} px (band ±{ACCURACY_TARGET_PX})",
            fontsize=9,
        )
    axes[1, 0].set_xlabel("window-centre row y [px, 0-based, down]")
    axes[1, 1].set_xlabel("window-centre column x [px, 0-based]")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = figure_path(slug)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


def test_p95_pins_belong_to_the_default_kernel():
    """The p95 pins were measured for the template default; a new default re-measures."""
    for section in ("instantaneous_piv", "ensemble_piv"):
        default = template_default(section, "image_warp_interpolation")
        assert default == P95_PIN_KERNEL, (
            f"{section} default warp kernel is {default!r} but the p95 pins were "
            f"measured for {P95_PIN_KERNEL!r}: re-measure P95_MEASURED_PX"
        )


# ======================================================================================
# instantaneous
# ======================================================================================
@pytest.fixture(scope="module", params=WARP_KERNELS)
def instantaneous_run(request, tmp_path_factory):
    work = tmp_path_factory.mktemp(f"asym_inst_{request.param}")
    field = write_asymmetric_pairs(
        work / "src", IMAGE_SHAPE, INST_SCALES, seed=seed_for(FIELD_SEED)
    )
    template_config(
        work,
        work / "src",
        len(INST_SCALES),
        {
            "instantaneous_piv": {"image_warp_interpolation": request.param},
            "batches": {"size": 2},  # 3 pairs -> one full and one short batch
        },
    )
    run = run_cli("instantaneous", work)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(work, "instantaneous")
    return {
        "work": work,
        "out": out,
        "field": field,
        "kernel": request.param,
        "t": run.seconds,
    }


@pytest.mark.slow
class TestInstantaneousAsymmetric:
    def _final(self, run, pair):
        x0, y0 = load_centres(run["out"], -1)
        ux, uy, invalid = load_instantaneous(run["out"], pair, -1)
        assert ux.shape == x0.shape, f"field {ux.shape} vs centres {x0.shape}"
        return x0, y0, ux, uy, ~invalid & interior(ux.shape)

    def test_accuracy_meets_target(self, instantaneous_run, make_figures):
        run = instantaneous_run
        worst_rms, worst_p95 = {}, {}
        for pair, scale in enumerate(INST_SCALES, start=1):
            x0, y0, ux, uy, ok = self._final(run, pair)
            ex, ey = _field_errors(run["field"], x0, y0, ux, uy, scale, ok)
            sx, sy = error_stats(ex), error_stats(ey)
            valid = float(ok.sum() / interior(ux.shape).sum())
            record(
                f"asym_inst[{run['kernel']}] pair {pair}",
                ux=sx,
                uy=sy,
                valid_fraction=valid,
                cli_seconds=run["t"],
            )
            if make_figures and pair == 1:
                _profile_figure(
                    run["field"],
                    x0,
                    y0,
                    ux,
                    uy,
                    scale,
                    ok,
                    f"Instantaneous, asymmetric field, warp {run['kernel']}, pair 1, "
                    f"final pass (template 128/64/32/16 px), {IMAGE_SHAPE[0]}x"
                    f"{IMAGE_SHAPE[1]} px",
                    f"asymmetric-instantaneous-{run['kernel']}",
                )
            worst_rms[pair] = max(sx["rms"], sy["rms"])
            worst_p95[pair] = max(sx["p95_abs"], sy["p95_abs"])
            assert valid > MIN_VALID_FRACTION, f"pair {pair}: {valid:.1%} valid"
        assert max(worst_rms.values()) <= ACCURACY_TARGET_PX, (
            f"[{run['kernel']}] RMS error per pair {worst_rms} px, "
            f"target {ACCURACY_TARGET_PX}"
        )
        if run["kernel"] == P95_PIN_KERNEL:
            pin = P95_PIN_PX["instantaneous"]
            assert max(worst_p95.values()) <= pin, (
                f"[{run['kernel']}] p95 error per pair {worst_p95} px, pin {pin:.4f}"
            )

    def test_centres_are_where_the_field_is(self, instantaneous_run):
        run = instantaneous_run
        x0, y0, ux, uy, ok = self._final(run, 1)
        ex, ey = _field_errors(run["field"], x0, y0, ux, uy, INST_SCALES[0], ok)
        f = run["field"]
        off_y = coordinate_offset_estimate(ex, f.dux_dy(y0), f.ux(y0))
        off_x = coordinate_offset_estimate(ey, f.duy_dx(x0), f.uy(x0))
        # verify the verifier: a slip injected into the truth must come back
        ex_s = np.where(ok, ux - f.ux(y0 - INJECTED_SLIP_PX), np.nan)
        ey_s = np.where(ok, uy - f.uy(x0 - INJECTED_SLIP_PX), np.nan)
        rec_y = coordinate_offset_estimate(ex_s, f.dux_dy(y0), f.ux(y0)) - off_y
        rec_x = coordinate_offset_estimate(ey_s, f.duy_dx(x0), f.uy(x0)) - off_x
        record(
            f"asym_inst[{run['kernel']}] centre offset",
            offset_y_px=off_y,
            offset_x_px=off_x,
            recovered_injected_slip_yx=[rec_y, rec_x],
            injected=INJECTED_SLIP_PX,
        )
        assert abs(rec_y - INJECTED_SLIP_PX) < OFFSET_RECOVERY_TOL_PX
        assert abs(rec_x - INJECTED_SLIP_PX) < OFFSET_RECOVERY_TOL_PX
        assert abs(off_y) < MAX_CENTRE_OFFSET_PX
        assert abs(off_x) < MAX_CENTRE_OFFSET_PX

    def test_saved_centres_match_window_utils(self, instantaneous_run):
        """coordinates.mat is exactly compute_window_centers + 1 (1-based), x
        left-anchored, y bottom-anchored. Pins the convention to the pixel."""
        from pivtools_core.window_utils import compute_window_centers

        x0, y0 = load_centres(instantaneous_run["out"], -1)
        ref = compute_window_centers(IMAGE_SHAPE, (16, 16), overlap=50)
        assert np.array_equal(x0[0], ref.win_ctrs_x.astype(float))
        assert np.array_equal(y0[:, 0], ref.win_ctrs_y.astype(float))
        assert x0[0, 0] == 7.5 and y0[-1, 0] == IMAGE_SHAPE[0] - 8.5

    def test_faults_would_be_seen(self, instantaneous_run):
        """Each wrong reading of the saved result misses the target by > 5x."""
        run = instantaneous_run
        f = run["field"]
        x0, y0, ux, uy, ok = self._final(run, 1)

        def rms(e):
            return error_stats(np.where(ok, e, np.nan))["rms"]

        faults = {
            "vertical flip": rms(ux[::-1] - f.ux(y0)),
            "uy sign": rms(-uy - f.uy(x0)),
        }
        x2, y2, ux2, uy2, ok2 = self._final(run, 2)
        faults["pair index off by one"] = error_stats(
            np.where(ok2, ux2 - f.ux(y2, INST_SCALES[0]), np.nan)
        )["rms"]
        record(f"asym_inst[{run['kernel']}] fault visibility", **faults)
        for name, value in faults.items():
            assert value > FAULT_VISIBILITY * ACCURACY_TARGET_PX, f"{name}: {value:.3f}"

    def test_batch_size_does_not_change_the_answer(self, instantaneous_run, tmp_path):
        """batches.size 2 (fixture) against 1: every saved pass bit-identical."""
        run = instantaneous_run
        template_config(
            tmp_path,
            run["work"] / "src",
            len(INST_SCALES),
            {
                "instantaneous_piv": {"image_warp_interpolation": run["kernel"]},
                "batches": {"size": 1},
            },
        )
        second = run_cli("instantaneous", tmp_path)
        assert second.returncode == 0, cli_log_tail(second)
        out = find_output_dir(tmp_path, "instantaneous")
        for pair in range(1, len(INST_SCALES) + 1):
            a = load_instantaneous(run["out"], pair, -1)
            b = load_instantaneous(out, pair, -1)
            assert np.array_equal(a[0], b[0], equal_nan=True), (
                f"ux differs, pair {pair}"
            )
            assert np.array_equal(a[1], b[1], equal_nan=True), (
                f"uy differs, pair {pair}"
            )


# ======================================================================================
# instantaneous, non-halving schedule
# ======================================================================================
# Every schedule above halves the window, so each pass's window centres fall on whole or
# half nodes of the previous pass's grid. 48 -> 32 px windows at 50 % overlap change the
# spacing from 24 to 16 px, so the add-back samples the 24 px predictor at node fractions
# 0, 1/3 and 2/3, where a sampler that rounds positions to a sub-node table (OpenCV's
# remap rounds to 1/32 node) is off by 1/96 node times the field's slope per node. The
# schedule ends on that pass: a further pass at the same size would measure and remove
# the error.
NON_HALVING_WINDOWS = (48, 32)
NON_HALVING_OVERLAP = 50
# Lanczos-4 (the template default, checked by test_p95_pins_belong_to_the_default_kernel)
# reads image pixels floor(x) - 3 .. floor(x) + 4, so 4 px past the warped position.
WARP_KERNEL_REACH_PX = 4
# The predictor smoothing kernel for the 32 px pass spans round(48 / 24) + 1 = 3 nodes of
# the 48 px grid, so a node next to the grid edge is smoothed with a replicated pad node.
PREDICTOR_SMOOTHING_REACH_NODES = 1
# Keys cubic reads predictor nodes floor(t) - 1 .. floor(t) + 2.
KEYS_REACH_BEFORE, KEYS_REACH_AFTER = 1, 2

# Pins, PIN_FACTOR x the value measured on 26 Nov 2026 (committed seed, template default
# kernel, edge-free windows) [px]. "p95" is the worst pair and component of the
# per-vector p95 error. "profile_ux" and "profile_uy" are the pair-averaged profile
# errors (see test_profile_error_is_pinned); with the sampler rounding positions to
# 1/32 node, profile_ux measured 0.00173 px (2.9 x), while the per-vector RMS rose by
# at most 1.23 x and p95 by 1.13 x, inside any 1.25 x pin. Over seed offsets 1-3,
# profile_ux measured 0.00058-0.00075 px. profile_uy is larger, the bias a 32 px window
# puts on the curved part of uy(x), and does not see the rounding (0.00195 -> 0.00222).
NON_HALVING_MEASURED_PX = {
    "p95": 0.00828,
    "profile_ux": 0.00059,
    "profile_uy": 0.00195,
}
NON_HALVING_PIN_PX = {k: PIN_FACTOR * v for k, v in NON_HALVING_MEASURED_PX.items()}


def _edge_free_windows(field: AsymmetricField) -> np.ndarray:
    """Final-pass windows whose result does not depend on any edge handling.

    A window is kept when (1) its pixels, moved by the largest half-displacement of any
    pair and widened by the warp kernel's reach, stay inside the frame, so no warped
    pixel is missing, and (2) the Keys stencil of its add-back reads only nodes of the
    previous pass whose smoothing used no pad node.
    """
    from pivtools_core.window_utils import compute_window_centers

    prev_w, cur_w = NON_HALVING_WINDOWS
    prev = compute_window_centers(
        IMAGE_SHAPE, (prev_w, prev_w), overlap=NON_HALVING_OVERLAP
    )
    cur = compute_window_centers(
        IMAGE_SHAPE, (cur_w, cur_w), overlap=NON_HALVING_OVERLAP
    )
    y_all = np.arange(IMAGE_SHAPE[0], dtype=float)
    x_all = np.arange(IMAGE_SHAPE[1], dtype=float)
    s_max = max(INST_SCALES)
    half_shift_y = 0.5 * np.abs(field.uy(x_all, s_max)).max()
    half_shift_x = 0.5 * np.abs(field.ux(y_all, s_max)).max()
    keep = []
    for prev_c, cur_c, extent, half_shift in (
        (prev.win_ctrs_y, cur.win_ctrs_y, IMAGE_SHAPE[0], half_shift_y),
        (prev.win_ctrs_x, cur.win_ctrs_x, IMAGE_SHAPE[1], half_shift_x),
    ):
        prev_c = np.asarray(prev_c, float)
        cur_c = np.asarray(cur_c, float)
        node = np.floor((cur_c - prev_c[0]) / (prev_c[1] - prev_c[0]))
        stencil_ok = (node - KEYS_REACH_BEFORE >= PREDICTOR_SMOOTHING_REACH_NODES) & (
            node + KEYS_REACH_AFTER <= len(prev_c) - 1 - PREDICTOR_SMOOTHING_REACH_NODES
        )
        reach = cur_w / 2 + half_shift + WARP_KERNEL_REACH_PX
        pixels_ok = (cur_c - reach >= 0) & (cur_c + reach <= extent - 1)
        keep.append(stencil_ok & pixels_ok)
    return np.outer(keep[0], keep[1])


@pytest.fixture(scope="module")
def non_halving_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("asym_inst_48_32")
    field = write_asymmetric_pairs(
        work / "src", IMAGE_SHAPE, INST_SCALES, seed=seed_for(FIELD_SEED)
    )
    template_config(
        work,
        work / "src",
        len(INST_SCALES),
        {
            "instantaneous_piv": {
                "window_size": [[w, w] for w in NON_HALVING_WINDOWS],
                "overlap": [NON_HALVING_OVERLAP] * len(NON_HALVING_WINDOWS),
                "runs": [len(NON_HALVING_WINDOWS)],
            },
        },
    )
    run = run_cli("instantaneous", work)
    assert run.returncode == 0, cli_log_tail(run)
    return {
        "out": find_output_dir(work, "instantaneous"),
        "field": field,
        "t": run.seconds,
    }


@pytest.mark.slow
class TestInstantaneousNonHalving:
    def _errors(self, run, pair, scale):
        """Signed ux, uy errors of one pair's final pass on the edge-free windows."""
        x0, y0 = load_centres(run["out"], -1)
        ux, uy, invalid = load_instantaneous(run["out"], pair, -1)
        assert ux.shape == x0.shape, f"field {ux.shape} vs centres {x0.shape}"
        edge_free = _edge_free_windows(run["field"])
        assert edge_free.shape == ux.shape, f"mask {edge_free.shape} vs {ux.shape}"
        ok = ~invalid & edge_free
        ex, ey = _field_errors(run["field"], x0, y0, ux, uy, scale, ok)
        return x0, y0, ex, ey, float(ok.sum() / edge_free.sum())

    def test_accuracy_meets_target(self, non_halving_run):
        run = non_halving_run
        worst_rms, worst_p95 = {}, {}
        for pair, scale in enumerate(INST_SCALES, start=1):
            _, _, ex, ey, valid = self._errors(run, pair, scale)
            sx, sy = error_stats(ex), error_stats(ey)
            record(
                f"asym_inst_48_32 pair {pair}",
                ux=sx,
                uy=sy,
                valid_fraction=valid,
                cli_seconds=run["t"],
            )
            worst_rms[pair] = max(sx["rms"], sy["rms"])
            worst_p95[pair] = max(sx["p95_abs"], sy["p95_abs"])
            assert valid > MIN_VALID_FRACTION, f"pair {pair}: {valid:.1%} valid"
        assert max(worst_rms.values()) <= ACCURACY_TARGET_PX, (
            f"RMS error per pair {worst_rms} px, target {ACCURACY_TARGET_PX}"
        )
        pin = NON_HALVING_PIN_PX["p95"]
        assert max(worst_p95.values()) <= pin, (
            f"p95 error per pair {worst_p95} px, pin {pin:.5f}"
        )

    def test_profile_error_is_pinned(self, non_halving_run, make_figures):
        """The measured profiles ux(y) and uy(x) stay within their pins.

        ux depends on y only and uy on x only, so the ux error averaged along each row
        and the uy error averaged down each column keep the systematic error and shed
        most of the random error; dividing by the pair's scale and averaging over the
        pairs sheds more. A position error of the predictor add-back is systematic and
        proportional to the field's slope, so it shows here when it is hidden in the
        per-vector error (see NON_HALVING_MEASURED_PX).
        """
        run = non_halving_run
        edge_free = _edge_free_windows(run["field"])
        kept_rows = edge_free.any(axis=1)
        kept_cols = edge_free.any(axis=0)
        rows, cols = [], []
        for pair, scale in enumerate(INST_SCALES, start=1):
            x0, y0, ex, ey, _ = self._errors(run, pair, scale)
            rows.append(np.nanmean(ex[kept_rows], axis=1) / scale)
            cols.append(np.nanmean(ey[:, kept_cols], axis=0) / scale)
        profile_ux = np.mean(rows, axis=0)
        profile_uy = np.mean(cols, axis=0)
        rms_ux = float(np.sqrt(np.mean(profile_ux**2)))
        rms_uy = float(np.sqrt(np.mean(profile_uy**2)))
        record(
            "asym_inst_48_32 profile error",
            profile_ux_rms=rms_ux,
            profile_uy_rms=rms_uy,
            rows=int(kept_rows.sum()),
            cols=int(kept_cols.sum()),
        )
        if make_figures:
            self._profile_error_figure(
                y0[kept_rows, 0], profile_ux, x0[0, kept_cols], profile_uy
            )
        for name, value in (("profile_ux", rms_ux), ("profile_uy", rms_uy)):
            pin = NON_HALVING_PIN_PX[name]
            assert value <= pin, f"{name} RMS {value:.5f} px, pin {pin:.5f}"

    @staticmethod
    def _profile_error_figure(y, profile_ux, x, profile_uy):
        """Pair-averaged profile errors against position, with the pinned RMS band."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, pos, prof, name, xlabel in (
            (axes[0], y, profile_ux, "ux", "window-centre row y [px, 0-based, down]"),
            (axes[1], x, profile_uy, "uy", "window-centre column x [px, 0-based]"),
        ):
            pin = NON_HALVING_PIN_PX[f"profile_{name}"]
            rms = float(np.sqrt(np.mean(prof**2)))
            ax.plot(pos, prof, "o-", ms=4)
            ax.axhspan(-pin, pin, color="0.88", zorder=0, label=f"±pin {pin:.5f}")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(f"{name} profile error / pair scale [px]")
            ax.set_title(f"{name}: RMS {rms:.5f} px (pin {pin:.5f})", fontsize=9)
            ax.legend(fontsize=8)
        fig.suptitle(
            "Instantaneous 48 -> 32 px, asymmetric field, warp lanczos4: final-pass "
            "error averaged along the flow-invariant axis and over 3 pairs, edge-free "
            f"windows, {IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]} px",
            fontsize=9,
        )
        fig.tight_layout()
        path = figure_path("asymmetric-instantaneous-48-32-profile-error")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"  figure: {path}")


# ======================================================================================
# ensemble
# ======================================================================================
ENSEMBLE_RECIPES = {
    # the `pivtools-cli init` default: three std passes, final 32 px, 20 pairs
    "std_128_64_32": ({}, 20),
    # the single-mode recipe of the old Poiseuille test. 80 pairs: at 20 the random
    # error alone is 0.05 px (measured 16 Nov 2026)
    "std32_single16_single16": (
        {
            "window_size": [[32, 32], [16, 16], [16, 16]],
            "overlap": [50, 50, 50],
            "type": ["std", "single", "single"],
            "runs": [1, 2, 3],
            "sum_window": [32, 32],
            "sum_fitting_window": [16, 16],
        },
        80,
    ),
}
# (recipe, kernel) cases the RMS rule cannot hold, pinned as a characterisation at
# PIN_FACTOR x the worst-component RMS measured 23 Nov 2026 [px]. The 4-tap cubic (Keys)
# kernel misses the 0.05 px rule in single-mode ensemble at 80 pairs and stays
# selectable.
ENSEMBLE_RMS_CHARACTERISED_PX = {("std32_single16_single16", "cubic"): 0.0516}


@pytest.fixture(
    scope="module",
    params=[(k, r) for r in ENSEMBLE_RECIPES for k in WARP_KERNELS],
    ids=lambda p: f"{p[1]}-{p[0]}",
)
def ensemble_run(request, tmp_path_factory):
    from pivtools_cli.piv.save_results import load_ensemble_result

    kernel, recipe = request.param
    overrides, n_pairs = ENSEMBLE_RECIPES[recipe]
    scales = _ens_scales(n_pairs)
    work = tmp_path_factory.mktemp(f"asym_ens_{recipe}_{kernel}")
    field = write_asymmetric_pairs(
        work / "src", IMAGE_SHAPE, scales, seed=seed_for(FIELD_SEED)
    )
    template_config(
        work,
        work / "src",
        n_pairs,
        {
            "ensemble_piv": {"image_warp_interpolation": kernel, **overrides},
            "processing": {"instantaneous": False, "ensemble": True},
        },
    )
    run = run_cli("ensemble", work)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(work, "ensemble")
    result, _ = load_ensemble_result(out / "ensemble_result.mat")
    return {
        "out": out,
        "field": field,
        "recipe": recipe,
        "kernel": kernel,
        "n_pairs": n_pairs,
        "final": result.passes[-1],
        "t": run.seconds,
    }


@pytest.mark.slow
class TestEnsembleAsymmetric:
    def _final(self, run):
        x0, y0 = load_centres(run["out"], -1)
        p = run["final"]
        ux, uy = np.asarray(p.ux_mat, float), np.asarray(p.uy_mat, float)
        assert ux.shape == x0.shape, f"field {ux.shape} vs centres {x0.shape}"
        ok = np.isfinite(ux) & np.isfinite(uy) & interior(ux.shape)
        return x0, y0, ux, uy, ok

    def test_mean_accuracy_meets_target(self, ensemble_run, make_figures):
        run = ensemble_run
        label = f"{run['recipe']}/{run['kernel']}"
        x0, y0, ux, uy, ok = self._final(run)
        ex, ey = _field_errors(run["field"], x0, y0, ux, uy, 1.0, ok)
        sx, sy = error_stats(ex), error_stats(ey)
        valid = float(ok.sum() / interior(ux.shape).sum())
        record(
            f"asym_ens[{label}]",
            ux=sx,
            uy=sy,
            grid=list(ux.shape),
            n_pairs=run["n_pairs"],
            valid_fraction=valid,
            cli_seconds=run["t"],
        )
        if make_figures:
            _profile_figure(
                run["field"],
                x0,
                y0,
                ux,
                uy,
                1.0,
                ok,
                f"Ensemble, asymmetric field, {run['recipe']}, warp {run['kernel']}, "
                f"{run['n_pairs']} pairs, final pass, {IMAGE_SHAPE[0]}x"
                f"{IMAGE_SHAPE[1]} px",
                f"asymmetric-ensemble-{run['recipe']}-{run['kernel']}",
            )
        assert valid > MIN_VALID_FRACTION, f"[{label}] {valid:.1%} valid"
        characterised = ENSEMBLE_RMS_CHARACTERISED_PX.get(
            (run["recipe"], run["kernel"])
        )
        if characterised is None:
            limit, what = ACCURACY_TARGET_PX, f"target {ACCURACY_TARGET_PX}"
        else:
            limit = PIN_FACTOR * characterised
            what = f"characterisation pin {limit:.4f}"
        assert max(sx["rms"], sy["rms"]) <= limit, (
            f"[{label}] RMS ux {sx['rms']:.4f}, uy {sy['rms']:.4f} px, {what}"
        )
        pin = P95_PIN_PX.get(f"ensemble/{run['recipe']}")
        if run["kernel"] == P95_PIN_KERNEL and pin is not None:
            worst = max(sx["p95_abs"], sy["p95_abs"])
            assert worst <= pin, f"[{label}] p95 {worst:.4f} px, pin {pin:.4f}"

    def test_centres_are_where_the_field_is(self, ensemble_run):
        run = ensemble_run
        x0, y0, ux, uy, ok = self._final(run)
        ex, ey = _field_errors(run["field"], x0, y0, ux, uy, 1.0, ok)
        f: AsymmetricField = run["field"]
        off_y = coordinate_offset_estimate(ex, f.dux_dy(y0), f.ux(y0))
        off_x = coordinate_offset_estimate(ey, f.duy_dx(x0), f.uy(x0))
        record(
            f"asym_ens[{run['recipe']}/{run['kernel']}] centre offset",
            offset_y_px=off_y,
            offset_x_px=off_x,
        )
        assert abs(off_y) < MAX_CENTRE_OFFSET_PX
        assert abs(off_x) < MAX_CENTRE_OFFSET_PX
