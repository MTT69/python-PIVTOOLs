"""Uniform sub-pixel shift sweep through the instantaneous correlator, every warp kernel.

Every particle moves by the same (dx, dy), so the truth is exact everywhere and the mean
over the field isolates systematic bias. Pass 1 (64 px) is undeformed; pass 2 (32 px)
correlates images warped by the pass-1 predictor, so its mean bias is the bias of the
deformation stage (warp kernel, predictor, taper).

Production function interrogated: ``InstantaneousCorrelatorCPU.correlate_batch`` with the
``pivtools-cli init`` template (gauss6, peak_mag + median outlier detection), changing only
the window schedule, the warp kernel and the taper.

Guards the uniform-shift bias rule (<= 0.01 px) for the Lanczos kernels; any taper or
predictor change that biases the mean shows here. The 4-tap cubic (Keys) kernel cannot
meet the rule on the deformed pass (it biases it by about 0.06 px) and stays selectable,
so its deformed-pass bias is a characterisation pin instead.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    PARTICLE_PEAK_COUNTS,
    PARTICLES_PER_PIXEL,
    PIN_FACTOR,
    UNIFORM_BIAS_TOLERANCE_PX,
    figure_path,
    interior,
    record,
    render_particles_integrated,
    seed_for,
    template_config,
    to_uint16,
)

pytestmark = pytest.mark.accuracy

IMAGE_SHAPE = (256, 256)
# Vectors rejected on a clean uniform shift (interior of a 15 x 15 grid: 1 vector = 0.6 %).
# Measured up to 3.0 % (5 of 169) with the 2.5 px particles; 1.7 x that.
MAX_INVALID_FRACTION = 0.05
# Sub-pixel shifts over one 2 px period of the symmetric-warp bias (each frame moves d/2).
SWEEP = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
SHIFTS = [(d, 0.0) for d in SWEEP] + [(0.0, d) for d in (0.5, 1.0, 1.5)] + [(2.5, -1.5)]
# Four independent particle seeds per shift: the pass-1 bias margin was 2.9 standard
# deviations with two (measured 16 Nov 2026).
SEEDS = tuple(seed_for(s) for s in (1, 2, 3, 4))
# Particle image sigma [px]: e^-2 diameters 2.5 and 4 px. The cubic bias grows with size.
SIGMAS = (0.625, 1.0)
# Particles are seeded this far beyond the frame [px] (larger than any shift).
MARGIN_PX = 16.0

KERNELS = ("cubic", "lanczos3", "lanczos4")
# Characterisation of the cubic kernel: worst deformed-pass (pass 2) mean bias over the
# sweep, both particle sizes and both components [px], committed seeds, measured
# 23 Nov 2026 with the weighted window mean removed before the taper. Pinned at
# PIN_FACTOR x these.
CUBIC_PASS2_BIAS_MEASURED_PX = {"square": 0.0587, "gaussian": 0.0586}


def _pair(shift, sigma, seed):
    dx, dy = shift
    H, W = IMAGE_SHAPE
    rng = np.random.default_rng([seed, int(1000 * sigma)])
    n = int(PARTICLES_PER_PIXEL * (H + 2 * MARGIN_PX) * (W + 2 * MARGIN_PX))
    x = rng.uniform(-MARGIN_PX, W + MARGIN_PX, n)
    y = rng.uniform(-MARGIN_PX, H + MARGIN_PX, n)
    amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
    a = render_particles_integrated(IMAGE_SHAPE, x - dx / 2, y - dy / 2, amp, sigma)
    b = render_particles_integrated(IMAGE_SHAPE, x + dx / 2, y + dy / 2, amp, sigma)
    return np.stack([to_uint16(a), to_uint16(b)]).astype(np.float32)


@pytest.fixture(scope="module")
def pairs():
    return {
        (shift, sigma, seed): _pair(shift, sigma, seed)
        for shift in SHIFTS
        for sigma in SIGMAS
        for seed in SEEDS
    }


def _sweep(tmp_path, pairs, kernel, window_type):
    """Mean bias (over interior vectors and seeds) per pass, shift and particle size."""
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )
    from pivtools_core.config import Config

    src = tmp_path / "src"
    src.mkdir()
    first = pairs[(SHIFTS[0], SIGMAS[0], SEEDS[0])]
    tifffile.imwrite(src / "B00001_A.tif", first[0].astype(np.uint16))
    tifffile.imwrite(src / "B00001_B.tif", first[1].astype(np.uint16))
    cfg_path = template_config(
        tmp_path,
        src,
        1,
        {
            "instantaneous_piv": {
                "window_size": [[64, 64], [32, 32]],
                "overlap": [50, 50],
                "runs": [1, 2],
                "image_warp_interpolation": kernel,
                "window_type": window_type,
            }
        },
    )
    config = Config(path=str(cfg_path))
    correlator = InstantaneousCorrelatorCPU(config, camera=1)
    out = {}
    for sigma in SIGMAS:
        for shift in SHIFTS:
            bias = np.zeros((2, 2))  # [pass, component]
            invalid = 0.0
            for seed in SEEDS:
                res = correlator.correlate_batch(
                    pairs[(shift, sigma, seed)][None], config=config, vector_masks=None
                )[0]
                for k, p in enumerate(res.passes):
                    ok = interior(p.ux_mat.shape) & ~p.nan_mask
                    bias[k, 0] += np.mean(p.ux_mat[ok] - shift[0]) / len(SEEDS)
                    bias[k, 1] += np.mean(p.uy_mat[ok] - shift[1]) / len(SEEDS)
                    invalid = max(
                        invalid, 1.0 - ok.sum() / interior(p.ux_mat.shape).sum()
                    )
            out[(sigma, shift)] = (bias, invalid)
    return out


def _figure(res, kernel, window_type):
    """Signed pass-2 ux bias against dx, one line per particle size, rule band shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sigma in SIGMAS:
        for k, style in ((0, ":"), (1, "-")):
            ax.plot(
                SWEEP,
                [res[(sigma, (d, 0.0))][0][k, 0] for d in SWEEP],
                style,
                marker="o",
                label=f"pass {k + 1}, particle e^-2 diameter {4 * sigma:g} px",
            )
    ax.axhspan(
        -UNIFORM_BIAS_TOLERANCE_PX,
        UNIFORM_BIAS_TOLERANCE_PX,
        color="0.85",
        label=f"rule ±{UNIFORM_BIAS_TOLERANCE_PX} px",
    )
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("uniform shift dx [px] (dy = 0)")
    ax.set_ylabel("mean ux error over interior vectors [px]")
    ax.set_title(
        f"Uniform-shift bias, instantaneous, warp {kernel}, taper {window_type}\n"
        f"256x256 px, 64 px then 32 px windows, mean of {len(SEEDS)} particle seeds",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = figure_path(f"uniform-shift-bias-{kernel}-{window_type}")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


@pytest.mark.parametrize("window_type", ["square", "gaussian"])
@pytest.mark.parametrize("kernel", KERNELS)
def test_deformed_pass_bias(tmp_path, pairs, kernel, window_type, make_figures):
    res = _sweep(tmp_path, pairs, kernel, window_type)
    if make_figures:
        _figure(res, kernel, window_type)
    worst = {"pass1": 0.0, "pass2": 0.0}
    per_sigma = {}
    worst_invalid = (0.0, None)
    for (sigma, shift), (bias, invalid) in res.items():
        if invalid > worst_invalid[0]:
            worst_invalid = (float(invalid), [sigma, list(shift)])
        b1, b2 = np.abs(bias[0]).max(), np.abs(bias[1]).max()
        worst["pass1"] = max(worst["pass1"], b1)
        worst["pass2"] = max(worst["pass2"], b2)
        per_sigma[sigma] = max(per_sigma.get(sigma, 0.0), b2)
    signed = {
        f"sigma{sigma}": [
            round(float(res[(sigma, (d, 0.0))][0][1, 0]), 4) for d in SWEEP
        ]
        for sigma in SIGMAS
    }
    record(
        f"uniform_sweep[{kernel},{window_type}]",
        max_abs_bias_pass1=worst["pass1"],
        max_abs_bias_pass2=worst["pass2"],
        max_abs_bias_pass2_by_sigma={str(k): v for k, v in per_sigma.items()},
        pass2_ux_bias_vs_dx=signed,
        dx_sweep=SWEEP,
        worst_invalid_fraction=worst_invalid[0],
        worst_invalid_at_sigma_shift=worst_invalid[1],
    )
    assert worst_invalid[0] < MAX_INVALID_FRACTION, (
        f"{worst_invalid[0]:.1%} of vectors invalid on a clean uniform shift at "
        f"{worst_invalid[1]}"
    )
    assert worst["pass1"] <= UNIFORM_BIAS_TOLERANCE_PX, (
        f"undeformed pass bias {worst['pass1']:.4f} px"
    )
    if kernel == "cubic":
        limit = PIN_FACTOR * CUBIC_PASS2_BIAS_MEASURED_PX[window_type]
        what = f"cubic characterisation pin {limit:.4f} px"
    else:
        limit, what = UNIFORM_BIAS_TOLERANCE_PX, f"rule {UNIFORM_BIAS_TOLERANCE_PX} px"
    assert worst["pass2"] <= limit, (
        f"[{kernel}, {window_type}] deformed pass mean bias {worst['pass2']:.4f} px "
        f"(by particle sigma {per_sigma}), {what}"
    )
