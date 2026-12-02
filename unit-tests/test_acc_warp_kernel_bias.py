"""Final-pass warp-kernel bias of the default kernel over one 2 px shift period.

Every particle moves by the same dx (dy = 0), dx = 4.0 .. 6.0 px in 0.1 px steps, so each
frame's half-shift sweeps a whole pixel of sub-pixel positions and the mean over the field
isolates the systematic bias the image warp leaves in the final pass.

Production function interrogated: ``InstantaneousCorrelatorCPU.correlate_batch`` with the
``pivtools-cli init`` template (128/64/32/16 px at 50 %, gaussian taper, gauss6), only the
warp kernel named. Frames are 512 x 512 px at 0.05 particles per pixel, particle e^-2
diameters d = 2, 3 and 5 px, three particle seeds per shift; vectors whose centre is
within one first-pass window (64 px) of an edge are left out.

Requirement: Lanczos-4 keeps the worst |mean ux error| <= 0.004 px at each diameter. This
test measured 0.0033, 0.0002 and 0.0028 px (d = 2, 3, 5) on 24 Nov 2026, committed seeds;
the cubic (Keys) kernel gives 0.012-0.067 px over the same diameters.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    PARTICLE_PEAK_COUNTS,
    figure_path,
    record,
    render_particles_integrated,
    seed_for,
    template_config,
    to_uint16,
)

pytestmark = [pytest.mark.accuracy, pytest.mark.slow]

KERNEL = "lanczos4"
IMAGE_SHAPE = (512, 512)
PARTICLES_PER_PIXEL = 0.05
DIAMETERS_PX = (2.0, 3.0, 5.0)
DX_SWEEP = [round(4.0 + 0.1 * i, 1) for i in range(21)]
SEEDS = tuple(seed_for(s) for s in (21, 22, 23))
# Particles are seeded this far beyond the frame [px] (larger than any shift).
MARGIN_PX = 24.0
# Vectors with a centre closer than this to an edge are left out [px]: one first-pass
# window, so no final-pass window reached the frame edge through its predictor.
EDGE_PX = 64.0
MAX_ABS_BIAS_PX = 0.004


def _pair(dx: float, diameter: float, seed: int) -> np.ndarray:
    H, W = IMAGE_SHAPE
    rng = np.random.default_rng([seed, int(10 * diameter), int(round(10 * dx))])
    n = int(PARTICLES_PER_PIXEL * (H + 2 * MARGIN_PX) * (W + 2 * MARGIN_PX))
    x = rng.uniform(-MARGIN_PX, W + MARGIN_PX, n)
    y = rng.uniform(-MARGIN_PX, H + MARGIN_PX, n)
    amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
    sigma = diameter / 4.0
    a = render_particles_integrated(IMAGE_SHAPE, x - dx / 2, y, amp, sigma)
    b = render_particles_integrated(IMAGE_SHAPE, x + dx / 2, y, amp, sigma)
    return np.stack([to_uint16(a), to_uint16(b)]).astype(np.float32)


def _figure(curves: dict[float, list[float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d, bias in curves.items():
        ax.plot(DX_SWEEP, bias, "-o", ms=3, label=f"particle e^-2 diameter {d:g} px")
    ax.axhspan(
        -MAX_ABS_BIAS_PX,
        MAX_ABS_BIAS_PX,
        color="0.88",
        zorder=0,
        label=f"requirement ±{MAX_ABS_BIAS_PX} px",
    )
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("uniform shift dx [px] (dy = 0)")
    ax.set_ylabel("mean ux error, final pass [px]")
    ax.set_title(
        f"Final-pass bias over one 2 px period, warp {KERNEL}, 512x512 px, 0.05 ppp,\n"
        f"template 128/64/32/16 px, mean of {len(SEEDS)} seeds, centres >= {EDGE_PX:g} px "
        "inside",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = figure_path(f"warp-kernel-bias-{KERNEL}")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


def test_default_kernel_bias_over_one_period(tmp_path, make_figures):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )
    from pivtools_core.config import Config

    src = tmp_path / "src"
    src.mkdir()
    first = _pair(DX_SWEEP[0], DIAMETERS_PX[0], SEEDS[0])
    tifffile.imwrite(src / "B00001_A.tif", first[0].astype(np.uint16))
    tifffile.imwrite(src / "B00001_B.tif", first[1].astype(np.uint16))
    cfg_path = template_config(
        tmp_path, src, 1, {"instantaneous_piv": {"image_warp_interpolation": KERNEL}}
    )
    config = Config(path=str(cfg_path))
    correlator = InstantaneousCorrelatorCPU(config, camera=1)
    H, W = IMAGE_SHAPE
    curves, worst = {}, {}
    for d in DIAMETERS_PX:
        bias = []
        for dx in DX_SWEEP:
            per_seed = []
            for seed in SEEDS:
                p = correlator.correlate_batch(
                    _pair(dx, d, seed)[None], config=config, vector_masks=None
                )[0].passes[-1]
                X, Y = np.meshgrid(
                    np.asarray(p.win_ctrs_x, float), np.asarray(p.win_ctrs_y, float)
                )
                inner = (X >= EDGE_PX) & (X <= W - 1 - EDGE_PX)
                inner &= (Y >= EDGE_PX) & (Y <= H - 1 - EDGE_PX)
                ok = inner & ~np.asarray(p.nan_mask, bool)
                per_seed.append(float(np.mean(np.asarray(p.ux_mat)[ok] - dx)))
            bias.append(float(np.mean(per_seed)))
        curves[d] = bias
        worst[d] = max(abs(b) for b in bias)
    record(
        f"warp_kernel_bias[{KERNEL}]",
        worst_abs_bias_by_diameter={str(d): v for d, v in worst.items()},
        mean_ux_error_vs_dx={
            str(d): [round(b, 5) for b in c] for d, c in curves.items()
        },
        dx_sweep=DX_SWEEP,
    )
    if make_figures:
        _figure(curves)
    for d, w in worst.items():
        assert w <= MAX_ABS_BIAS_PX, (
            f"[{KERNEL}] d = {d} px: worst final-pass bias {w:.4f} px over one period, "
            f"requirement {MAX_ABS_BIAS_PX} px"
        )
