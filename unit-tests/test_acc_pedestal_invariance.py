"""Pedestal invariance: adding a constant to both frames must not change the vectors.

A cross-correlation of mean-removed windows is invariant to a constant offset. The
instantaneous C correlator (``PIV_2d_cross_correlate.c``) removes the taper-weighted mean
sum(w * I) / sum(w) before applying the taper w, so a pedestal cancels exactly for every
taper. Tapering first would leave P * (w - mean(w)) in both windows for any non-square
taper: a copy of the taper that correlates with itself at zero displacement.

Part A drives ``InstantaneousCorrelatorCPU`` directly for each instantaneous taper
('bsingle' and 'singlepix' need a SumWindow and belong to ensemble single mode). Only
interior windows valid in both runs are compared: the warp zero-fills outside the frame,
so edge windows legitimately move under a pedestal.
Part B is a case met on a real recording: a
321-count pedestal under 30-count particles with sigma 2 read noise, through the CLI with
the default pipeline, plus the two controls that say which ingredient is responsible.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    ACCURACY_TARGET_PX,
    PARTICLE_SIGMA_PX,
    PARTICLES_PER_PIXEL,
    cli_log_tail,
    error_stats,
    find_output_dir,
    interior,
    load_instantaneous,
    record,
    render_particles_integrated,
    run_cli,
    seed_for,
    template_config,
)

from pivtools_core.run_errors import EmptyVectorFieldError

pytestmark = pytest.mark.accuracy

SHIFT = (3.4, -2.1)  # (dx, dy) px, y down
# Particles are seeded this far beyond the 256 px frame [px], larger than the shift.
CLEAN_MARGIN_PX = 16.0
# Particle peaks are drawn uniformly from this fraction of the case's peak up to it.
MIN_PEAK_FRACTION = 0.75
# (pedestal counts, particle peak counts): a mild pedestal, and the real-recording ratio
PEDESTAL_CASES = {"100_under_1000": (100.0, 1000.0), "321_under_30": (321.0, 30.0)}
# Largest change of any interior vector when the pedestal is added [px]. The change is
# float32 round-off of the mean removal: measured up to 1.6e-5 px over 5 seeds with the
# square taper, and 1.3e-5 px (square) and 9.5e-6 px (gaussian) here. 6 x the square
# maximum.
INVARIANCE_TOLERANCE_PX = 1e-4
# The clean reference must be nearly all valid, or a case proves nothing.
MIN_REFERENCE_VALID = 0.95
# Valid fraction may fall by at most this much when the pedestal is added (one vector of
# the 13 x 13 pass-2 interior is 0.6 %).
MAX_VALID_DROP = 0.01


def _clean_pair(peak, shape=(256, 256)):
    H, W = shape
    margin = CLEAN_MARGIN_PX
    rng = np.random.default_rng(seed_for(7))
    n = int(PARTICLES_PER_PIXEL * (H + 2 * margin) * (W + 2 * margin))
    x = rng.uniform(-margin, W + margin, n)
    y = rng.uniform(-margin, H + margin, n)
    amp = rng.uniform(MIN_PEAK_FRACTION * peak, peak, n)
    a = render_particles_integrated(
        shape, x - SHIFT[0] / 2, y - SHIFT[1] / 2, amp, PARTICLE_SIGMA_PX
    )
    b = render_particles_integrated(
        shape, x + SHIFT[0] / 2, y + SHIFT[1] / 2, amp, PARTICLE_SIGMA_PX
    )
    return np.stack([a, b]).astype(np.float32)


def _correlate(tmp_path, images, window_type, tag):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )
    from pivtools_core.config import Config

    work = tmp_path / tag
    src = work / "src"
    src.mkdir(parents=True)
    tifffile.imwrite(src / "B00001_A.tif", images[0])
    tifffile.imwrite(src / "B00001_B.tif", images[1])
    cfg_path = template_config(
        work,
        src,
        1,
        {
            "instantaneous_piv": {
                "window_size": [[64, 64], [32, 32]],
                "overlap": [50, 50],
                "runs": [1, 2],
                "window_type": window_type,
            }
        },
    )
    config = Config(path=str(cfg_path))
    res = InstantaneousCorrelatorCPU(config, camera=1).correlate_batch(
        images[None], config=config, vector_masks=None
    )[0]
    return res.passes


# ======================================================================================
# A. correlator, every instantaneous taper
# ======================================================================================
@pytest.mark.parametrize("case", list(PEDESTAL_CASES))
@pytest.mark.parametrize("window_type", ["square", "gaussian"])
def test_pedestal_does_not_change_vectors(tmp_path, window_type, case):
    pedestal, peak = PEDESTAL_CASES[case]
    clean = _clean_pair(peak)
    ref = _correlate(tmp_path, clean, window_type, "ref")
    stats = {}
    failure = None
    try:
        ped = _correlate(tmp_path, clean + np.float32(pedestal), window_type, "ped")
    except EmptyVectorFieldError as exc:  # no valid vector left: asserted below
        failure = repr(exc)[:200]
        ped = None
    if ped is not None:
        for k, (r, p) in enumerate(zip(ref, ped, strict=True), start=1):
            inner = interior(r.ux_mat.shape)
            ref_ok = inner & ~r.nan_mask
            both = ref_ok & ~p.nan_mask
            change = np.hypot(p.ux_mat - r.ux_mat, p.uy_mat - r.uy_mat)
            stats[f"pass{k}"] = {
                "ref_valid": float(ref_ok.sum() / inner.sum()),
                "ped_valid": float((inner & ~p.nan_mask).sum() / inner.sum()),
                "max_change_px": float(change[both].max()) if both.any() else None,
                "ref_rms_err_px": error_stats(
                    np.hypot(r.ux_mat - SHIFT[0], r.uy_mat - SHIFT[1])[ref_ok]
                )["rms"],
            }
    record(f"pedestal[{window_type},{case}]", raised=failure, **stats)
    assert failure is None, f"pedestal made the correlator raise: {failure}"
    for name, s in stats.items():
        assert s["ref_valid"] > MIN_REFERENCE_VALID, (
            f"{name}: clean reference only {s['ref_valid']:.0%} valid"
        )
        assert s["ped_valid"] >= s["ref_valid"] - MAX_VALID_DROP, (
            f"{name}: valid fraction fell from {s['ref_valid']:.0%} to "
            f"{s['ped_valid']:.0%}"
        )
        assert s["max_change_px"] is not None, f"{name}: no window valid in both runs"
        assert s["max_change_px"] < INVARIANCE_TOLERANCE_PX, (
            f"{name}: pedestal moved an interior vector by {s['max_change_px']:.2e} px"
        )


# ======================================================================================
# B. the real-recording case through the CLI default pipeline
# ======================================================================================
# Synthetic stand-in for the recording (same generator, seed, size, shift, windows and
# batch size as the original control), written as uint16 TIFF pairs.
REC_SIDE = 1024
REC_PAIRS = 4
REC_SHIFT_DY_DX = (
    3,
    5,
)  # frame B = frame A rolled by this, so ux = +5, uy = +3 (y down)
REC_PPP = 0.02
REC_WINDOWS = [128, 64, 32]
# 12-bit camera range of the recording.
REC_MAX_COUNTS = 4095
# Vector rings dropped at each side: the 32 px final pass sees the zero-filled border.
REC_BORDER_VECTORS = 3
MIN_CLI_VALID = 0.95
# RMS limit with sigma 2 read noise [px]: the noisy control measured 0.090 mean, 0.108 max
# over 5 seeds; mean + 5 sd. The clean 0.05 px target does not apply.
NOISY_RMS_LIMIT_PX = 0.15
CLI_CASES = {
    # name: (pedestal counts, particle peak counts, read-noise sigma counts)
    "weak_pedestal321_particles30_noise2": (321.0, 30.0, 2.0),  # the recording
    "bright_no_pedestal_particles2000": (0.0, 2000.0, 0.0),  # bright control
    "control_no_pedestal_particles30_noise2": (0.0, 30.0, 2.0),  # is it the noise?
    "control_pedestal321_particles30_no_noise": (321.0, 30.0, 0.0),  # the pedestal?
}


def _recording_particle_image(rng, side, ppp, peak):
    from scipy.ndimage import gaussian_filter

    img = np.zeros((side, side), dtype=np.float64)
    n = int(ppp * side * side)
    np.add.at(
        img,
        (rng.integers(0, side, n), rng.integers(0, side, n)),
        rng.uniform(0.3, 1.0, n),
    )
    img = gaussian_filter(img, sigma=1.0, mode="wrap")
    return img * (peak / img.max())


@pytest.fixture(scope="module", params=list(CLI_CASES))
def cli_case(request, tmp_path_factory):
    pedestal, peak, noise = CLI_CASES[request.param]
    work = tmp_path_factory.mktemp(request.param)
    src = work / "src"
    src.mkdir()
    rng = np.random.default_rng(seed_for(7))
    for p in range(1, REC_PAIRS + 1):
        clean = _recording_particle_image(rng, REC_SIDE, REC_PPP, peak) + pedestal
        a = clean + (rng.normal(0, noise, clean.shape) if noise else 0.0)
        b = np.roll(clean, REC_SHIFT_DY_DX, axis=(0, 1)) + (
            rng.normal(0, noise, clean.shape) if noise else 0.0
        )
        for frame, img in (("A", a), ("B", b)):
            tifffile.imwrite(
                src / f"B{p:05d}_{frame}.tif",
                np.clip(np.rint(img), 0, REC_MAX_COUNTS).astype(np.uint16),
            )
    template_config(
        work,
        src,
        REC_PAIRS,
        {
            "instantaneous_piv": {
                "window_size": [[w, w] for w in REC_WINDOWS],
                "overlap": [50] * len(REC_WINDOWS),
                "runs": [len(REC_WINDOWS)],
            },
            "batches": {"size": 2},
        },
    )
    return request.param, work, run_cli("instantaneous", work)


@pytest.mark.slow
def test_default_pipeline_survives_a_pedestal(cli_case):
    name, work, run = cli_case
    dy, dx = REC_SHIFT_DY_DX
    summary = {"returncode": run.returncode, "cli_seconds": run.seconds}
    try:
        out = find_output_dir(work, "instantaneous")
        ux, uy, invalid = load_instantaneous(out, 1, -1)
        inner = interior(ux.shape, REC_BORDER_VECTORS)
        ok = inner & ~invalid
        summary.update(
            valid_fraction=float(ok.sum() / inner.sum()),
            ux=error_stats((ux - dx)[ok]) if ok.any() else None,
            uy=error_stats((uy - dy)[ok]) if ok.any() else None,
        )
    except (FileNotFoundError, OSError) as exc:  # no output: asserted as 0 % valid
        summary.update(valid_fraction=0.0, no_output=repr(exc)[:160])
    log = (run.stdout + "\n" + run.stderr).splitlines()
    summary["error_lines"] = [
        ln.split("] ", 1)[-1][:200] for ln in log if "ERROR" in ln
    ][:3]
    record(f"pedestal_cli[{name}]", **summary)
    assert summary["valid_fraction"] > MIN_CLI_VALID, (
        f"[{name}] {summary['valid_fraction']:.0%} valid vectors, exit code "
        f"{run.returncode}\n" + cli_log_tail(run, 12)
    )
    worst = max(summary["ux"]["rms"], summary["uy"]["rms"])
    limit = NOISY_RMS_LIMIT_PX if CLI_CASES[name][2] else ACCURACY_TARGET_PX
    assert worst < limit, f"[{name}] RMS error {worst:.3f} px, limit {limit} px"
