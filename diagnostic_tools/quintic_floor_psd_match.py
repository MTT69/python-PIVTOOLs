"""Analytic bspline5 noise floor against white noise warped by the quintic B-spline.

Two independent warps produce the empirical truth:
  * scipy.ndimage.map_coordinates(order=5, mode='mirror'), float64;
  * a PROTOTYPE quintic warp build (libprotowarp.dll, kernel 4, float32,
    production Phase A/B symmetric warp, shared predictor), the warp the
    2026-11-16 kernel comparison measured. Prototype, not production.

The compared quantity is E_S(k) = E|DFT2(w_B (u - m))|^2 (env = 1, no crop),
which analytic_floor_single returns as |fftshift(E_S)| at the absolute level of
unit-variance noise. The estimator is the mean periodogram over independent
interior windows; its standard error is the sample std / sqrt(n).

Outputs: one figure (data +-2 SE, bspline5 model, the Lanczos-3 model wrongly
applied, and the residual in standard errors, all on shared axes per case) and
a JSON of the statistics.

Runs only on branch ``feature/quintic-kspace-floor`` (cc53035): it needs the
``bspline5`` kernel in ``kspace_floor_psd.KERNEL_TAPS``, parked with the quintic
warp on 20 Nov 2026. On ``main`` ``analytic_floor_single(..., "bspline5")``
raises ``ValueError: unknown kernel``. Its Lanczos-3 comparison arm calls the
floor with the kernel name ``lanczos``, which ``main`` has since renamed
``lanczos3``; it is left as the experiment ran. It also needs the prototype warp build
``libprotowarp.dll`` (``--dll-dir``). The last run's statistics are
``D:\\PIVTOOLS_data\\quintic_floor_2026-11-17\\psd_match.json``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIG_DIR = ROOT / "figures" / "debug"
DEFAULT_OUT = Path(r"D:\PIVTOOLS_data\quintic_floor_2026-11-17")
PROTO_KERNEL_QUINTIC = 4  # warp_proto.c kernel id of the quintic B-spline
MARGIN = 40  # px; mirror-boundary prefilter transient |z1|^40 = 2e-15
GAP = 40  # px between windows; warped-noise covariance at lag 40 < 1e-13
Z_FAMILY_ALPHA = 1e-4  # family-wise false-alarm for the max |z| gate
PRED_GRID = 4  # constant predictor stored on a PRED_GRID x PRED_GRID grid


def load_proto(dll_dir: Path) -> ctypes.CDLL:
    """Load the prototype warp DLL and declare proto_warp_batch."""
    path = dll_dir / "libprotowarp.dll"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing (prototype warp build output)")
    os.add_dll_directory(str(dll_dir))
    lib = ctypes.CDLL(str(path))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    ci = ctypes.c_int
    lib.proto_warp_batch.restype = ci
    lib.proto_warp_batch.argtypes = [f32] * 6 + [ci] * 5 + [f32, f32] + [ci] * 3
    return lib


def warp_proto(lib: ctypes.CDLL, a: np.ndarray, b: np.ndarray, dy: float, dx: float):
    """Symmetric quintic warp of one pair by a constant predictor (dy, dx)."""
    H, W = a.shape
    ia = np.ascontiguousarray(a[None], np.float32)
    ib = np.ascontiguousarray(b[None], np.float32)
    oa, ob = np.zeros_like(ia), np.zeros_like(ib)
    pdy = np.full((PRED_GRID, PRED_GRID), dy, np.float32)
    pdx = np.full((PRED_GRID, PRED_GRID), dx, np.float32)
    cy = np.linspace(0, H - 1, PRED_GRID).astype(np.float32)
    cx = np.linspace(0, W - 1, PRED_GRID).astype(np.float32)
    rc = lib.proto_warp_batch(
        ia,
        ib,
        oa,
        ob,
        pdy,
        pdx,
        1,
        H,
        W,
        PRED_GRID,
        PRED_GRID,
        cy,
        cx,
        PROTO_KERNEL_QUINTIC,
        1,
        0,
    )
    if rc != 0:
        raise RuntimeError(f"proto_warp_batch returned {rc}")
    return oa[0].astype(np.float64), ob[0].astype(np.float64)


def warp_scipy(a: np.ndarray, b: np.ndarray, dy: float, dx: float):
    """Same symmetric warp with scipy's float64 quintic spline."""
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    wa = ndimage.map_coordinates(a, [yy - dy / 2, xx - dx / 2], order=5, mode="mirror")
    wb = ndimage.map_coordinates(b, [yy + dy / 2, xx + dx / 2], order=5, mode="mirror")
    return wa, wb


def periodograms(frame: np.ndarray, w_B: np.ndarray, hole: bool) -> np.ndarray:
    """fftshifted |DFT2(w_B (u - m))|^2 for each independent interior window."""
    sh, sw = w_B.shape
    H, W = frame.shape
    wins = np.stack(
        [
            frame[y : y + sh, x : x + sw]
            for y in range(MARGIN, H - MARGIN - sh + 1, sh + GAP)
            for x in range(MARGIN, W - MARGIN - sw + 1, sw + GAP)
        ]
    )
    if hole:
        wins = wins - (wins * w_B).sum(axis=(1, 2), keepdims=True) / w_B.sum()
    return np.fft.fftshift(np.abs(np.fft.fft2(wins * w_B)) ** 2, axes=(-2, -1))


def frac_distance(x: float) -> float:
    """Distance of ``x`` from the nearest integer (the warp's sub-pixel shift)."""
    return abs(x - round(x))


def main() -> None:
    """Compare the analytic floor with both empirical warps; write JSON and figure."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--dll-dir",
        type=Path,
        required=True,
        help="folder containing the prototype quintic warp build libprotowarp.dll (exports proto_warp_batch, kernel 4 = quintic B-spline)",
    )
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-images", type=int, default=64, help="frames per case and warp")
    ap.add_argument("--img", type=int, default=512, help="square image size, px")
    ap.add_argument("--seed", type=int, default=2026_11_17)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pivtools_cli.piv.piv_backend.base import CrossCorrelator
    from pivtools_cli.piv.piv_backend.kspace_floor_psd import analytic_floor_single

    lib = load_proto(args.dll_dir)
    rng = np.random.default_rng(args.seed)
    bsingle = np.asarray(
        CrossCorrelator._window_weight_fun((24, 24), "bsingle", (24, 24)), np.float64
    )
    cases = [
        ("flat 16, d=(0, 0.5)", np.ones((16, 16)), 0.0, 0.5),
        ("flat 16, d=(0, 1.0)", np.ones((16, 16)), 0.0, 1.0),
        ("flat 16, d=(1.0, 0.5)", np.ones((16, 16)), 1.0, 0.5),
        ("bsingle 24, d=(0, 1.0)", bsingle, 0.0, 1.0),
    ]

    # warp agreement on one shared noise pair (prototype float32 vs scipy float64)
    a0 = rng.standard_normal((args.img, args.img))
    b0 = rng.standard_normal((args.img, args.img))
    pa, pb = warp_proto(lib, a0, b0, 0.7, 1.3)
    sa, sb = warp_scipy(a0, b0, 0.7, 1.3)
    inner = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
    warp_diff = float(max(np.abs(pa - sa)[inner].max(), np.abs(pb - sb)[inner].max()))

    stats = {"warp_proto_vs_scipy_max_abs_interior": warp_diff, "cases": []}
    fig, axes = plt.subplots(
        len(cases), 2, figsize=(12, 3.4 * len(cases)), squeeze=False
    )
    for row, (label, w_B, dy, dx) in enumerate(cases):
        fx, fy = frac_distance(dx / 2), frac_distance(dy / 2)
        ones = np.ones(w_B.shape)
        model = analytic_floor_single(fx, fy, ones, w_B, "bspline5", True)
        wrong = analytic_floor_single(fx, fy, ones, w_B, "lanczos", True)
        z_max = float(norm.isf(Z_FAMILY_ALPHA / (2 * w_B.size)))
        case = {"label": label, "fx": fx, "fy": fy, "z_gate": z_max}
        per = {}
        for name, warp in (("proto", warp_proto), ("scipy", warp_scipy)):
            pw = []
            for _ in range(args.n_images):
                a = rng.standard_normal((args.img, args.img))
                b = rng.standard_normal((args.img, args.img))
                wa, wb = (
                    warp(lib, a, b, dy, dx) if name == "proto" else warp(a, b, dy, dx)
                )
                pw.append(periodograms(wa, w_B, True))
                pw.append(periodograms(wb, w_B, True))
            pw = np.concatenate(pw)
            mean = pw.mean(0)
            se = pw.std(0, ddof=1) / np.sqrt(pw.shape[0])
            live = model > 1e-12 * model.max()
            z = (mean[live] - model[live]) / se[live]
            zw = (mean[live] - wrong[live]) / se[live]
            per[name] = (mean, se)
            case[name] = {
                "n_windows": int(pw.shape[0]),
                "median_rel_se": float(np.median(se[live] / model[live])),
                "max_abs_z": float(np.abs(z).max()),
                "mean_z2": float(np.mean(z**2)),
                "max_abs_z_lanczos_floor": float(np.abs(zw).max()),
                "median_rel_dev_lanczos_floor": float(
                    np.median(np.abs(wrong[live] / model[live] - 1))
                ),
            }
        stats["cases"].append(case)

        sh, sw = w_B.shape
        cy, cx = sh // 2, sw // 2
        for col, (axis_name, sl, n_ax) in enumerate(
            (("kx (ky = 0)", np.s_[cy, :], sw), ("ky (kx = 0)", np.s_[:, cx], sh))
        ):
            ax = axes[row, col]
            k = (np.arange(n_ax) - n_ax // 2) / n_ax
            for name, mk, off in (("proto", "o", -0.004), ("scipy", "s", 0.004)):
                mean, se = per[name]
                ax.errorbar(
                    k + off,
                    mean[sl],
                    yerr=2 * se[sl],
                    fmt=mk,
                    ms=3,
                    lw=0.8,
                    label=f"empirical, {name} warp (±2 SE)",
                )
            ax.plot(k, model[sl], "k-", lw=1.5, label="analytic floor, bspline5")
            ax.plot(
                k, wrong[sl], "r--", lw=1.2, label="analytic floor, lanczos (wrong)"
            )
            ax.set_xlabel(f"{axis_name} wavenumber [cycles/px]")
            ax.set_ylabel("E_S(k) [noise variance x px^2]")
            ax2 = ax.twinx()
            mean, se = per["proto"]
            # same bins as the statistics: the exact DC hole carries no signal
            # (its empirical value is round-off over round-off), so it is blank
            live_sl = model[sl] > 1e-12 * model.max()
            resid = np.full(n_ax, np.nan)
            resid[live_sl] = (mean[sl][live_sl] - model[sl][live_sl]) / se[sl][live_sl]
            ax2.plot(
                k,
                resid,
                color="tab:green",
                marker=".",
                lw=0.6,
                label="residual, proto vs bspline5 [SE]",
            )
            ax2.axhline(z_max, color="tab:green", ls=":", lw=0.8)
            ax2.axhline(-z_max, color="tab:green", ls=":", lw=0.8)
            ax2.set_ylabel("residual [standard errors]", color="tab:green")
            ax2.set_ylim(-3 * z_max, 3 * z_max)
            ax.set_title(
                f"{label} px  (fx={fx:.2f}, fy={fy:.2f}), {axis_name} cut", fontsize=9
            )
            if row == 0 and col == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
    fig.suptitle(
        "Quintic B-spline coloured noise floor: analytic bspline5 model vs white noise "
        "warped by the PROTOTYPE quintic warp and by scipy (order 5, mirror)\n"
        f"{args.n_images} pairs x 2 frames per case, {args.img}^2 px, window-mean hole on, "
        "env = 1, no crop; dotted lines = Bonferroni |z| gate at family alpha 1e-4",
        fontsize=10,
    )
    fig.tight_layout()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = args.fig_dir / "2026-11-17-quintic-floor-psd-match.png"
    fig.savefig(fig_path, dpi=130)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "psd_match.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("figure:", fig_path)


if __name__ == "__main__":
    main()
