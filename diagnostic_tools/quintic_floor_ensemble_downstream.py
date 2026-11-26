"""Downstream check: ensemble k-space stresses with a quintic warp, right vs wrong floor.

Synthetic ensemble with KNOWN stress: every pair is a uniform displacement
(U + u_i, V + v_i), u_i ~ N(0, sigma_u^2), v_i ~ N(0, sigma_v^2), drawn
independently, so the displacement PDF in every window is the per-pair
distribution and the true stresses are the realised sample (co)variances of
(u_i, v_i). Particles are pixel-integrated Gaussians (erf), placed at
x_m -+ d_i/2 in frames A and B, plus independent white sensor noise.

Arms (same images, same production ensemble pipeline, run_ensemble_piv on an
in-process Dask client):
  quintic_bspline5 : warp = PROTOTYPE quintic B-spline (libprotowarp, kernel 4);
                     coloured floor built with kernel 'bspline5'
  quintic_lanczos  : same warp; floor built with 'lanczos' (wrong model)
  lanczos_lanczos  : production Lanczos-3 warp (installed libfusedwarp) and the
                     'lanczos' floor (production control)

How the quintic warp is swapped in (prototype, NOT production): after
EnsembleCorrelatorCPU._load_libraries() the class attribute ``_lib_fw`` is
replaced by ``ProtoWarp``, whose ``fused_symmetric_warp_batch`` forwards the
correlator's exact call (cpu_ensemble.py _fused_warp_batch) to
proto_warp_batch with kernel 4; the interp_mode argument is ignored, as in
the prototype's own warp swap. The config keeps image_warp_interpolation = 'lanczos'
(the validator accepts only cubic|lanczos); the floor kernel is substituted by
wrapping kspace_floor_psd.build_P_grid, which the accumulator imports at call
time. The fit sidecar therefore still records warp_kernel = 'lanczos'.

Runs only on branch ``feature/quintic-kspace-floor`` (cc53035), not on ``main``:
  * the ``bspline5`` floor kernel is in ``kspace_floor_psd.KERNEL_TAPS`` only there,
    parked with the quintic warp on 20 Nov 2026; on ``main`` the quintic_bspline5
    arm raises ``ValueError: unknown kernel``;
  * its config names final-pass infill ``biharmonic``, which ``main`` no longer
    accepts, and warp kernel ``lanczos``, since renamed ``lanczos3``.
    Changing either changes the measured stresses, so they are left as the experiment
    ran.
It also needs the prototype warp build ``libprotowarp.dll`` (``--dll-dir``).
The last runs are in ``D:\\PIVTOOLS_data\\quintic_floor_2026-11-17\\ensemble\\``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(r"D:\PIVTOOLS_data\quintic_floor_2026-11-17\ensemble")
DEFAULT_FIG_DIR = ROOT / "figures" / "debug"
PROTO_KERNEL_QUINTIC = 4  # warp_proto.c kernel id
COUNTS_PER_UNIT = 20000.0  # particle amplitude 1 -> 20000 counts (uint16 headroom)
PEDESTAL = 2000.0  # counts; keeps negative noise excursions above 0 before uint16
EDGE_WINDOWS = 2  # windows dropped at each edge: warp border fill + predictor edges
ARMS = {
    "quintic_bspline5": ("proto", "bspline5"),
    "quintic_lanczos": ("proto", "lanczos"),
    "lanczos_lanczos": ("installed", "lanczos"),
}


def render(shape, x, y, amp, diameter):
    """Pixel-integrated Gaussian particles, sigma = d/4, pixel (i, j) covers
    [j-0.5, j+0.5] x [i-0.5, i+0.5]; 6-sigma support."""
    h, w = shape
    s = diameter / 4.0
    k = int(np.ceil(6.0 * s)) + 1
    off = np.arange(-k, k + 1)
    ix = np.rint(x).astype(np.int64)
    iy = np.rint(y).astype(np.int64)
    c = 1.0 / (np.sqrt(2.0) * s)
    norm = s * np.sqrt(np.pi / 2.0)
    px = ix[:, None] + off[None, :]
    py = iy[:, None] + off[None, :]
    gx = norm * (erf((px + 0.5 - x[:, None]) * c) - erf((px - 0.5 - x[:, None]) * c))
    gy = norm * (erf((py + 0.5 - y[:, None]) * c) - erf((py - 0.5 - y[:, None]) * c))
    val = amp[:, None, None] * gy[:, :, None] * gx[:, None, :]
    pyy = np.broadcast_to(py[:, :, None], val.shape)
    pxx = np.broadcast_to(px[:, None, :], val.shape)
    ok = (pyy >= 0) & (pyy < h) & (pxx >= 0) & (pxx < w)
    img = np.zeros(h * w)
    np.add.at(img, pyy[ok] * w + pxx[ok], val[ok])
    return img.reshape(h, w)


def make_images(args, src: Path) -> dict:
    """Render the ensemble, write uint16 TIFFs, return the realised truth."""
    import tifffile

    rng = np.random.default_rng(args.seed)
    h = w = args.img
    margin = (
        3 * args.diameter
        + abs(args.U)
        + abs(args.V)
        + 6 * max(args.sigma_u, args.sigma_v)
    )
    area = (h + 2 * margin) * (w + 2 * margin)
    u = args.U + args.sigma_u * rng.standard_normal(args.n_pairs)
    v = args.V + args.sigma_v * rng.standard_normal(args.n_pairs)
    src.mkdir(parents=True, exist_ok=True)
    for i in range(args.n_pairs):
        n = rng.poisson(args.ppp * area)
        xm = rng.uniform(-margin, w + margin, n)
        ym = rng.uniform(-margin, h + margin, n)
        amp = rng.uniform(0.8, 1.0, n)
        for frame, sgn in (("A", -0.5), ("B", 0.5)):
            img = render((h, w), xm + sgn * u[i], ym + sgn * v[i], amp, args.diameter)
            img = img + args.noise * 0.9 * rng.standard_normal((h, w))  # 0.9 = mean amp
            counts = np.clip(np.rint(PEDESTAL + COUNTS_PER_UNIT * img), 0, 65535)
            tifffile.imwrite(
                src / f"B{i + 1:05d}_{frame}.tif", counts.astype(np.uint16)
            )
    return {
        "uu": float(np.var(u)),
        "vv": float(np.var(v)),
        "uv": float(np.mean((u - u.mean()) * (v - v.mean()))),
        "U": float(u.mean()),
        "V": float(v.mean()),
    }


class ProtoWarp:
    """Stands in for libfusedwarp: forwards the ensemble correlator's call to
    the prototype quintic warp (kernel 4); interp_mode is ignored."""

    def __init__(self, dll_dir: Path):
        path = dll_dir / "libprotowarp.dll"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing (prototype warp build output)")
        os.add_dll_directory(str(dll_dir))
        self.lib = ctypes.CDLL(str(path))
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        ci = ctypes.c_int
        self.lib.proto_warp_batch.restype = ci
        self.lib.proto_warp_batch.argtypes = (
            [f32] * 6 + [ci] * 5 + [f32, f32] + [ci] * 3
        )
        self.calls = 0

    def fused_symmetric_warp_batch(
        self,
        a,
        b,
        oa,
        ob,
        pdy,
        pdx,
        N,
        H,
        W,
        nPY,
        nPX,
        cy,
        cx,
        interp_mode,
        shared_predictor,
        round_shifts,
    ):
        self.calls += 1
        return self.lib.proto_warp_batch(
            a,
            b,
            oa,
            ob,
            pdy,
            pdx,
            N,
            H,
            W,
            nPY,
            nPX,
            cy,
            cx,
            PROTO_KERNEL_QUINTIC,
            shared_predictor,
            round_shifts,
        )


def config_dict(src: Path, base: Path, n_pairs: int) -> dict:
    """Ensemble config of the experiment: 3 std 32 px passes, kspace coloured floor."""
    return {
        "calibration": {"active": "scale_factor"},
        "paths": {
            "source_paths": [str(src)],
            "base_paths": [str(base)],
            "camera_count": 1,
            "camera_numbers": [1],
        },
        "images": {
            "num_images": n_pairs,
            "image_format": ["B%05d_A.tif", "B%05d_B.tif"],
            "image_type": "standard",
            "start_index": 1,
            "frame_stride": 0,
            "pair_stride": 1,
            "pairing_preset": "ab_format",
        },
        "processing": {
            "backend": "cpu",
            "omp_threads": 2,
            "dask_workers_per_node": 2,
            "dask_memory_limit": "4GB",
            "dask_max_in_flight_per_worker": 3,
        },
        "batches": {"batch_size": 50},
        "ensemble_piv": {
            "window_size": [[32, 32], [32, 32], [32, 32]],
            "overlap": [50, 50, 50],
            "type": ["std", "std", "std"],
            "runs": [3],
            "peak_finder": "gaussian",
            "fit_method": "kspace",
            "kspace_floor": "coloured",
            "image_warp_interpolation": "lanczos",
            "gradient_correction": True,
            "predictor_smoothing": False,
        },
        "outlier_detection": {"enabled": False, "methods": []},
        "infilling": {
            "mid_pass": {"method": "nearest", "parameters": {}},
            "final_pass": {"method": "biharmonic", "parameters": {}},
        },
        "ensemble_outlier_detection": {"enabled": False, "methods": []},
        "ensemble_infilling": {
            "mid_pass": {"method": "nearest", "parameters": {}},
            "final_pass": {"method": "biharmonic", "parameters": {}},
        },
        "filters": [],
        "masking": {"enabled": False},
    }


def run_arm(
    name: str, warp: str, floor_kernel: str, src: Path, out: Path, args
) -> dict:
    """Run one arm through run_ensemble_piv with the warp and floor swaps applied.

    Returns the final-pass fields (edge windows dropped), their medians and standard
    errors, and the swap call counts that prove each swap took effect.
    """
    import yaml
    from dask.distributed import Client

    from pivtools_cli.piv.piv_backend import kspace_floor_psd
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_cli.piv.save_results import (
        get_ensemble_output_path,
        load_ensemble_result,
    )
    from pivtools_cli.piv_cluster.cluster import LOOPBACK_ANY_PORT
    from pivtools_core.config import Config, reload_config
    from pivtools_core.ensemble import run_ensemble_piv

    ws = out / name
    if ws.exists():
        shutil.rmtree(ws)
    base = ws / "output"
    base.mkdir(parents=True)
    cfg_path = ws / "config.yaml"
    cfg_path.write_text(yaml.dump(config_dict(src, base, args.n_pairs)))
    reload_config()
    config = Config(path=str(cfg_path))
    output_path = get_ensemble_output_path(config, camera=1, use_uncalibrated=True)

    if EnsembleCorrelatorCPU._lib_corr is None:
        EnsembleCorrelatorCPU._load_libraries()
    installed = EnsembleCorrelatorCPU._lib_fw
    if isinstance(installed, ProtoWarp):
        raise RuntimeError("class warp handle left swapped by a previous arm")
    proto = ProtoWarp(args.dll_dir) if warp == "proto" else None
    if proto is not None:
        EnsembleCorrelatorCPU._lib_fw = proto

    real_build = kspace_floor_psd.build_P_grid
    floor_calls = []

    def build_P_grid(env_auto, kernel, hole, weight_B, **kw):
        if kernel != "lanczos":
            raise RuntimeError(f"config warp kernel {kernel!r}, expected 'lanczos'")
        floor_calls.append(floor_kernel)
        return real_build(env_auto, floor_kernel, hole, weight_B, **kw)

    kspace_floor_psd.build_P_grid = build_P_grid
    client = Client(
        processes=False,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address=LOOPBACK_ANY_PORT,
        worker_dashboard_address=LOOPBACK_ANY_PORT,
    )
    try:
        run_ensemble_piv(
            config=config,
            client=client,
            camera_num=1,
            source_path=src,
            output_path=output_path,
            base_path=base,
        )
    finally:
        client.close()
        kspace_floor_psd.build_P_grid = real_build
        EnsembleCorrelatorCPU._lib_fw = installed
    if proto is not None and proto.calls == 0:
        raise RuntimeError("prototype warp was never called: the swap did not take")
    if not floor_calls:
        raise RuntimeError(
            "build_P_grid was never called: the floor patch did not take"
        )

    res, _ = load_ensemble_result(output_path / "ensemble_result.mat")
    p = res.passes[-1]
    sl = np.s_[EDGE_WINDOWS:-EDGE_WINDOWS, EDGE_WINDOWS:-EDGE_WINDOWS]
    fields = {
        k: np.asarray(getattr(p, k), float)[sl]
        for k in ("ux_mat", "uy_mat", "UU_stress", "VV_stress", "UV_stress")
    }
    return {
        "proto_warp_calls": proto.calls if proto else 0,
        "floor_kernel_calls": floor_calls,
        "fields": {k: v.tolist() for k, v in fields.items()},
        "median": {k: float(np.nanmedian(v)) for k, v in fields.items()},
        "sem": {
            k: float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()))
            for k, v in fields.items()
        },
        "n_windows": int(np.isfinite(fields["UU_stress"]).sum()),
    }


def figure(summary: dict, fig_dir: Path, args) -> Path:
    """Per-window UU and VV ratio to truth for each arm, as box plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = summary["truth"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, tkey in ((axes[0], "UU_stress", "uu"), (axes[1], "VV_stress", "vv")):
        for i, r in enumerate(summary["arms"].values()):
            vals = np.asarray(r["fields"][key]).ravel() / truth[tkey]
            vals = vals[np.isfinite(vals)]
            ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False)
            ax.plot(i, np.median(vals), "ko")
            ax.annotate(
                f"{np.median(vals):.3f}",
                (i, np.median(vals)),
                xytext=(8, 0),
                textcoords="offset points",
                fontsize=8,
            )
        ax.axhline(
            1.0, color="tab:green", lw=1, label="truth (realised sample variance)"
        )
        ax.set_xticks(range(len(summary["arms"])))
        ax.set_xticklabels(
            [a.replace("_", "\nfloor: ", 1) for a in summary["arms"]], fontsize=8
        )
        ax.set_ylabel(f"{key} / true {tkey} [-]")
        ax.set_title(
            f"{key}: per-window ratio to truth ({tkey} = {truth[tkey]:.4f} px^2)",
            fontsize=9,
        )
        ax.legend(fontsize=7)
    fig.suptitle(
        "Ensemble k-space stresses, final pass (32 px std, 50% overlap): warp kernel x "
        "coloured-floor kernel\n"
        f"{args.n_pairs} pairs {args.img}^2 px, d = {args.diameter} px, ppp {args.ppp}, "
        f"noise {args.noise} x mean amplitude, U = {args.U}, V = {args.V} px "
        f"(fx = {abs(args.U / 2 - round(args.U / 2)):.2f}, "
        f"fy = {abs(args.V / 2 - round(args.V / 2)):.2f}); quintic warp = PROTOTYPE",
        fontsize=9,
    )
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"2026-11-17-quintic-floor-ensemble-stress-{args.tag}.png"
    fig.savefig(path, dpi=130)
    return path


def main() -> None:
    """Render the ensemble, run each arm, write summary.json and the figure."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--dll-dir",
        type=Path,
        required=True,
        help="folder containing the prototype quintic warp build libprotowarp.dll (exports proto_warp_batch, kernel 4 = quintic B-spline)",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--tag", default="base", help="suffix for outputs")
    ap.add_argument("--n-pairs", type=int, default=400)
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument(
        "--diameter", type=float, default=4.0, help="e^-2 particle diameter, px"
    )
    ap.add_argument("--ppp", type=float, default=0.04)
    ap.add_argument(
        "--noise", type=float, default=0.2, help="sensor noise std / mean amplitude"
    )
    ap.add_argument("--sigma-u", type=float, default=0.5, help="px")
    ap.add_argument("--sigma-v", type=float, default=0.3, help="px")
    ap.add_argument("--U", type=float, default=4.5, help="mean x displacement, px")
    ap.add_argument("--V", type=float, default=1.0, help="mean y displacement, px")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    import logging

    logging.getLogger().setLevel(logging.WARNING)
    out = args.out_dir / args.tag
    src = out / "source"
    if src.exists():
        shutil.rmtree(src)
    truth = make_images(args, src)
    print("truth:", truth, flush=True)
    summary = {
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "truth": truth,
        "arms": {},
    }
    for arm in args.arms:
        warp, floor_kernel = ARMS[arm]
        print(f"arm {arm}: warp={warp}, floor={floor_kernel}", flush=True)
        r = run_arm(arm, warp, floor_kernel, src, out, args)
        summary["arms"][arm] = r
        print(
            f"  median UU/true {r['median']['UU_stress'] / truth['uu']:.4f} "
            f"VV/true {r['median']['VV_stress'] / truth['vv']:.4f} "
            f"ux {r['median']['ux_mat']:.4f} uy {r['median']['uy_mat']:.4f} "
            f"n_win {r['n_windows']} proto_calls {r['proto_warp_calls']}",
            flush=True,
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("figure:", figure(summary, args.fig_dir, args))


if __name__ == "__main__":
    main()
