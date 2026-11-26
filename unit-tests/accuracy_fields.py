"""Shared helpers for the accuracy tests (``test_acc_*.py``, marker ``accuracy``).

Everything a test needs is generated deterministically at test time into ``tmp_path``,
so a fresh clone runs every accuracy test (no git-ignored guard data).

Conventions (the ones the pipeline stores, see ``save_results.py``):
  * pixel coordinates are 0-based; a particle at ``x`` is centred on pixel index ``x``;
  * y is DOWN (row index); displacements are frame B minus frame A in that frame;
  * ``coordinates.mat`` holds window centres 1-based, so ``centre_0based = saved - 1``.

The asymmetric field is evaluated at the MIDPOINT of each particle's path
(A = m - u(m)/2, B = m + u(m)/2), the location a symmetric-warp PIV estimate refers to.

Pass rule: RMS error <= 0.05 px per component on clean synthetic images,
uniform-shift bias <= 0.01 px, and p95 pinned at 1.25 x its measured value for the
template's default warp kernel. The 4-tap cubic kernel cannot meet the rules and stays
selectable, so its numbers are characterisation pins at the same 1.25 x. Tolerances are set from measured values over five
seeds (16 Nov 2026) times a stated margin.

Two environment knobs exist for re-measuring tolerances, never for a normal run:
  * ``PIVTOOLS_ACC_RESULTS=<file.jsonl>`` appends every measured number (``record``);
  * ``PIVTOOLS_ACC_SEED_OFFSET=<n>`` shifts every seed by ``n * SEED_STRIDE`` (seed spread).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import scipy.io
import tifffile
import yaml
from scipy.special import erf

REPO_ROOT = Path(__file__).resolve().parent.parent
# Debug figures (``--make-figures``) land beside the other debug figures of the repo.
FIGURE_DIR = REPO_ROOT / "figures" / "debug"

SEED_OFFSET = int(os.environ.get("PIVTOOLS_ACC_SEED_OFFSET", "0"))
# Seeds are spaced this far apart so offset seeds never collide with committed ones.
SEED_STRIDE = 1000

# Velocity accuracy target for end-to-end tests on clean synthetic data [px], applied to
# the RMS error of each component.
ACCURACY_TARGET_PX = 0.05
# Systematic bias on a uniform shift [px]: one fifth of the RMS target.
UNIFORM_BIAS_TOLERANCE_PX = 0.01
# A pin sits this factor above its measured value: the p95 error of the default kernel,
# and the characterisation pins of the cubic kernel, which cannot meet the rules.
PIN_FACTOR = 1.25

# Gaussian particle image: sigma [px] (e^-2 diameter 4 sigma = 4 px, FWHM 2.35 px) and
# seeding density [particles per pixel], about 15 particles per 16 x 16 window.
PARTICLE_SIGMA_PX = 1.0
PARTICLES_PER_PIXEL = 0.06
# Peak counts of one particle before summation; uint16 never saturates at this density.
PARTICLE_PEAK_COUNTS = (6000.0, 9000.0)
# Particles are seeded this far beyond the frame [px] so none appears or vanishes.
SEED_MARGIN_PX = 12.0
# Renderer support: a particle is integrated out to this many sigma.
RENDER_CUTOFF_SIGMA = 6.0
# Particles rendered per vectorised block (bounds the temporary arrays to ~100 MB).
RENDER_CHUNK = 20000


def seed_for(base: int) -> int:
    """The committed seed ``base``, shifted when PIVTOOLS_ACC_SEED_OFFSET is set."""
    return base + SEED_STRIDE * SEED_OFFSET


def record(name: str, **values: Any) -> None:
    """Print the measured numbers and append them to $PIVTOOLS_ACC_RESULTS if set."""
    clean = {
        k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
        for k, v in values.items()
    }
    print(f"  [measured] {name}: {json.dumps(clean)}")
    path = os.environ.get("PIVTOOLS_ACC_RESULTS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, **clean}) + "\n")


def figure_path(slug: str) -> Path:
    """``figures/debug/YYYY-MM-DD-acc-<slug>.png`` (directory created)."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURE_DIR / f"{date.today().isoformat()}-acc-{slug}.png"


# --------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------
def render_particles_integrated(
    shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    amp: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Pixel-integrated Gaussian particles, float64: the camera model.

    Pixel (i, j) covers [j - 0.5, j + 0.5] x [i - 0.5, i + 0.5]; its value is the integral
    of ``amp * exp(-r^2 / 2 sigma^2)`` over the pixel divided by the pixel area (separable,
    erf). Checked against a brute-force quadrature in ``test_acc_generators.py``.

    Point sampling is not used: at sigma 0.625 px it differs from the integrated image by
    16 % of the peak and moved the cubic deformed-pass bias by 0.0096 px, as much as the
    0.01 px bias tolerance (measured 16 Nov 2026).
    """
    h, w = shape
    k = int(np.ceil(RENDER_CUTOFF_SIGMA * sigma)) + 1
    off = np.arange(-k, k + 1)
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    amp = np.asarray(amp, np.float64)
    ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    img = np.zeros(h * w, np.float64)
    c = 1.0 / (np.sqrt(2.0) * sigma)
    norm = sigma * np.sqrt(np.pi / 2.0)
    for a in range(0, x.size, RENDER_CHUNK):
        sl = slice(a, a + RENDER_CHUNK)
        px = ix[sl, None] + off[None, :]
        py = iy[sl, None] + off[None, :]
        gx = norm * (
            erf((px + 0.5 - x[sl, None]) * c) - erf((px - 0.5 - x[sl, None]) * c)
        )
        gy = norm * (
            erf((py + 0.5 - y[sl, None]) * c) - erf((py - 0.5 - y[sl, None]) * c)
        )
        val = amp[sl, None, None] * gy[:, :, None] * gx[:, None, :]
        pyy = np.broadcast_to(py[:, :, None], val.shape)
        pxx = np.broadcast_to(px[:, None, :], val.shape)
        ok = (pyy >= 0) & (pyy < h) & (pxx >= 0) & (pxx < w)
        img += np.bincount(pyy[ok] * w + pxx[ok], weights=val[ok], minlength=h * w)
    return img.reshape(h, w)


def to_uint16(img: np.ndarray) -> np.ndarray:
    """Round to uint16 with a fixed scale (no per-image normalisation); refuse clipping."""
    if img.max() > 65535.0 or img.min() < 0.0:
        raise ValueError(
            f"image range [{img.min():.1f}, {img.max():.1f}] exceeds uint16"
        )
    return np.rint(img).astype(np.uint16)


# --------------------------------------------------------------------------------------
# the asymmetric known field
# --------------------------------------------------------------------------------------
class AsymmetricField:
    """ux depends on y only, uy on x only (divergence-free), neither symmetric.

        ux(y) = s * (2.0 + 3.0 * y/H + 0.8 * sin(2 pi y/H + 0.7))        2.5 .. 5.0 px
        uy(x) = s * (-0.9 + 1.5 * x/W + 0.6 * sin(4 pi x/W))           -1.1 .. 0.9 px

    ``s`` is the pair scale. Both profiles are non-monotonic (needed by
    ``coordinate_offset_estimate``). A vertical flip changes ux by up to about 3 px, a uy
    sign error by up to 2 px, a transposition is caught by the non-square image, and a
    wrong pair index by the 15 % scale steps.
    """

    def __init__(self, shape: tuple[int, int]):
        self.H, self.W = shape

    def ux(self, y: np.ndarray, scale: float = 1.0) -> np.ndarray:
        t = np.asarray(y, float) / self.H
        return scale * (2.0 + 3.0 * t + 0.8 * np.sin(2 * np.pi * t + 0.7))

    def uy(self, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
        t = np.asarray(x, float) / self.W
        return scale * (-0.9 + 1.5 * t + 0.6 * np.sin(4 * np.pi * t))

    def dux_dy(self, y: np.ndarray, scale: float = 1.0) -> np.ndarray:
        t = np.asarray(y, float) / self.H
        return scale * (3.0 + 0.8 * 2 * np.pi * np.cos(2 * np.pi * t + 0.7)) / self.H

    def duy_dx(self, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
        t = np.asarray(x, float) / self.W
        return scale * (1.5 + 0.6 * 4 * np.pi * np.cos(4 * np.pi * t)) / self.W


def write_asymmetric_pairs(
    out_dir: Path,
    shape: tuple[int, int],
    scales: tuple[float, ...],
    seed: int,
) -> AsymmetricField:
    """Write ``B%05d_A.tif`` / ``B%05d_B.tif`` (uint16), one pair per entry of ``scales``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    field = AsymmetricField(shape)
    H, W = shape
    n = int(PARTICLES_PER_PIXEL * (H + 2 * SEED_MARGIN_PX) * (W + 2 * SEED_MARGIN_PX))
    for p, s in enumerate(scales, start=1):
        rng = np.random.default_rng([seed, p])
        xm = rng.uniform(-SEED_MARGIN_PX, W + SEED_MARGIN_PX, n)
        ym = rng.uniform(-SEED_MARGIN_PX, H + SEED_MARGIN_PX, n)
        amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
        hx = 0.5 * field.ux(ym, s)
        hy = 0.5 * field.uy(xm, s)
        a = render_particles_integrated(shape, xm - hx, ym - hy, amp, PARTICLE_SIGMA_PX)
        b = render_particles_integrated(shape, xm + hx, ym + hy, amp, PARTICLE_SIGMA_PX)
        tifffile.imwrite(out_dir / f"B{p:05d}_A.tif", to_uint16(a))
        tifffile.imwrite(out_dir / f"B{p:05d}_B.tif", to_uint16(b))
    return field


def write_uniform_pairs(
    out_dir: Path,
    shape: tuple[int, int],
    shifts_dx_dy: list[tuple[float, float]],
    seed: int,
) -> None:
    """One uint16 pair per (dx, dy): every particle moves by the same amount (y down)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = shape
    margin = SEED_MARGIN_PX + max(max(abs(dx), abs(dy)) for dx, dy in shifts_dx_dy)
    n = int(PARTICLES_PER_PIXEL * (H + 2 * margin) * (W + 2 * margin))
    for p, (dx, dy) in enumerate(shifts_dx_dy, start=1):
        rng = np.random.default_rng([seed, p])
        xm = rng.uniform(-margin, W + margin, n)
        ym = rng.uniform(-margin, H + margin, n)
        amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
        a = render_particles_integrated(
            shape, xm - dx / 2, ym - dy / 2, amp, PARTICLE_SIGMA_PX
        )
        b = render_particles_integrated(
            shape, xm + dx / 2, ym + dy / 2, amp, PARTICLE_SIGMA_PX
        )
        tifffile.imwrite(out_dir / f"B{p:05d}_A.tif", to_uint16(a))
        tifffile.imwrite(out_dir / f"B{p:05d}_B.tif", to_uint16(b))


# --------------------------------------------------------------------------------------
# config + CLI
# --------------------------------------------------------------------------------------
def template_config(
    work: Path, source: Path, num_pairs: int, overrides: dict[str, Any] | None = None
) -> Path:
    """Write ``work/config.yaml`` = the CLI default template + paths + ``overrides``.

    Starting from ``create_default_config`` means the test exercises the defaults a user
    gets from ``pivtools-cli init``, and no key the Config class ignores can sneak in.
    ``overrides`` is ``{section: {key: value}}``; a section value that is not a dict
    replaces the section (e.g. ``{"filters": []}``). A key the template does not carry
    raises, because it is probably one Config ignores.
    """
    from pivtools_cli.cli import create_default_config

    work.mkdir(parents=True, exist_ok=True)
    (work / "base").mkdir(exist_ok=True)
    cfg_path = work / "config.yaml"
    create_default_config(str(cfg_path))
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["paths"].update(
        source_paths=[str(source)],
        base_paths=[str(work / "base")],
        camera_numbers=[1],
        camera_count=1,
    )
    cfg["images"]["num_images"] = num_pairs
    cfg["processing"]["omp_threads"] = 2
    cfg["logging"]["file"] = str(work / "pypiv.log")
    for section, values in (overrides or {}).items():
        if isinstance(values, dict) and isinstance(cfg.get(section), dict):
            unknown = set(values) - set(cfg[section])
            if unknown:
                raise KeyError(
                    f"override {section}.{sorted(unknown)} is not in the CLI template; "
                    "a key the template does not carry is probably one Config ignores"
                )
            cfg[section].update(values)
        else:
            cfg[section] = values
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def template_default(section: str, key: str) -> Any:
    """The value ``pivtools-cli init`` writes for ``section.key``."""
    import tempfile

    from pivtools_cli.cli import create_default_config

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        create_default_config(str(path))
        return yaml.safe_load(path.read_text(encoding="utf-8"))[section][key]


class CliRun(NamedTuple):
    """Outcome of one ``python -m pivtools_cli.cli`` subprocess."""

    returncode: int
    stdout: str
    stderr: str
    seconds: float


# Wall-clock limit of one CLI run [s]; the slowest case (80-pair single mode) takes
# about 100 s at 50 % machine load.
CLI_TIMEOUT_S = 900.0


def run_cli(mode: str, work: Path) -> CliRun:
    """``python -m pivtools_cli.cli <mode>`` in ``work`` (reads ``work/config.yaml``)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("PIV_CAMERA", None)
    env.pop("PIV_ACTIVE_PATHS", None)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pivtools_cli.cli", mode],
        cwd=str(work),
        capture_output=True,
        text=True,
        env=env,
        timeout=CLI_TIMEOUT_S,
        check=False,
    )
    return CliRun(proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0)


def cli_log_tail(run: CliRun, n: int = 25) -> str:
    """The last ``n`` lines of a CLI run's combined output, for assertion messages."""
    lines = (run.stdout + "\n" + run.stderr).splitlines()
    return "\n".join(lines[-n:])


# --------------------------------------------------------------------------------------
# reading results
# --------------------------------------------------------------------------------------
def load_centres(out_dir: Path, pass_index: int) -> tuple[np.ndarray, np.ndarray]:
    """0-based window-centre grids (x, y) of one pass from ``coordinates.mat``."""
    mat = scipy.io.loadmat(
        str(out_dir / "coordinates.mat"), struct_as_record=False, squeeze_me=True
    )
    c = np.atleast_1d(mat["coordinates"])[pass_index]
    x, y = np.asarray(c.x, float), np.asarray(c.y, float)
    if x.size == 0:
        raise ValueError(f"pass {pass_index} has no saved coordinates in {out_dir}")
    return x - 1.0, y - 1.0


def find_output_dir(work: Path, kind: str) -> Path:
    """The single output folder of ``kind`` ('instantaneous'/'ensemble') under work/base."""
    hits = [
        p.parent for p in (work / "base").rglob("coordinates.mat") if kind in p.parts
    ]
    if len(hits) != 1:
        raise FileNotFoundError(
            f"expected one {kind} output under {work / 'base'}, found {hits}"
        )
    return hits[0]


def load_instantaneous(
    out_dir: Path, pair: int, pass_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ux, uy, invalid) of one saved pass of ``%05d.mat`` (template vector_format)."""
    mat = scipy.io.loadmat(
        str(out_dir / f"{pair:05d}.mat"), struct_as_record=False, squeeze_me=True
    )
    res = np.atleast_1d(mat["piv_result"])[pass_index]
    ux, uy = np.asarray(res.ux, float), np.asarray(res.uy, float)
    invalid = np.asarray(res.b_mask).astype(bool) | ~np.isfinite(ux) | ~np.isfinite(uy)
    return ux, uy, invalid


def error_stats(err: np.ndarray) -> dict[str, float]:
    """Bias, median |e|, RMS, p95 |e|, max |e| and count of the finite entries."""
    e = np.asarray(err, float).ravel()
    e = e[np.isfinite(e)]
    if e.size == 0:
        raise ValueError("no finite error values to summarise")
    a = np.abs(e)
    return {
        "bias": float(e.mean()),
        "median_abs": float(np.median(a)),
        "rms": float(np.sqrt(np.mean(e**2))),
        "p95_abs": float(np.percentile(a, 95)),
        "max_abs": float(a.max()),
        "n": int(e.size),
    }


def interior(shape: tuple[int, int], border: int = 1) -> np.ndarray:
    """Mask that drops ``border`` vectors on every side (image-edge windows)."""
    m = np.zeros(shape, bool)
    m[border:-border, border:-border] = True
    return m


def coordinate_offset_estimate(
    err: np.ndarray, gradient: np.ndarray, displacement: np.ndarray
) -> float:
    """Offset d [px] between the saved centres and where the measured field belongs.

    A coordinate slip d gives ``err = gradient * d``. A warp-kernel bias is a function of
    the displacement with a 2 px period (each frame moves by half the displacement), and
    because the displacement is a function of position it would be mistaken for a slip.
    Both are fitted together, ``err = d*gradient + c + a*sin(pi u) + b*cos(pi u)``, and d
    returned. The field must not be monotonic, otherwise the two cannot be separated.
    """
    ok = np.isfinite(err) & np.isfinite(gradient)
    u = displacement[ok]
    design = np.column_stack(
        [gradient[ok], np.ones(ok.sum()), np.sin(np.pi * u), np.cos(np.pi * u)]
    )
    coeffs, *_ = np.linalg.lstsq(design, err[ok], rcond=None)
    return float(coeffs[0])
