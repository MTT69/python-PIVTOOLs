"""The run manifest end to end, through the CLI and the GUI's script entry.

Each test runs the production CLI (or ``pivtools_core/<mode>.py`` as the GUI's
job runner does) as a subprocess on a 96x96 px, 4-pair synthetic set: one Dask
worker, two OMP threads. Pins:

- a clean run leaves a ``complete`` manifest naming its config snapshot;
- a failed run leaves a ``failed`` manifest with the error, and exits non-zero;
- a rerun into a populated folder is refused before writing; ``--overwrite``
  recomputes;
- a rerun with a changed processing setting names the key;
- with two datasets, one failing, the other completes and the run exits non-zero;
- an ensemble resume is refused when a processing setting changed, and runs
  when none did;
- an ensemble resume of passes saved by another PIVTOOLs version is refused,
  and runs with ``--allow-code-change``;
- the script entry prints the one failure line the GUI reads.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from scipy.special import erf

from pivtools_core.run_errors import FAILURE_LINE_PREFIX

SIZE = 96
N_PAIRS = 4
SHIFT_PX = 2.0
E2E_TIMEOUT_S = 900
# The worktree under test, first on the subprocesses' path, so they import this
# checkout and not an installed copy.
REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.slow


def _pix(c: np.ndarray, n: int, sigma: float = 1.0) -> np.ndarray:
    """Pixel-integrated 1-D Gaussian profiles (erf differences), one row per particle."""
    edges = np.arange(n + 1) - 0.5
    cdf = 0.5 * (1 + erf((edges[None, :] - c[:, None]) / (np.sqrt(2) * sigma)))
    return np.diff(cdf, axis=1)


def _particle_pair(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-integrated Gaussian particles; B is A shifted by SHIFT_PX in x."""
    rng = np.random.default_rng(seed)
    n = 350
    x = rng.uniform(-8, SIZE + 8, n)
    y = rng.uniform(-8, SIZE + 8, n)
    amp = rng.uniform(1500, 3000, n) * 2 * np.pi
    py = _pix(y, SIZE)
    frames = []
    for dx in (0.0, SHIFT_PX):
        img = np.einsum("p,pi,pj->ij", amp, py, _pix(x + dx, SIZE))
        frames.append(np.clip(img + 50, 0, 65535).astype(np.uint16))
    return frames[0], frames[1]


def _write_images(src: Path) -> None:
    src.mkdir(parents=True)
    for i in range(1, N_PAIRS + 1):
        a, b = _particle_pair(i)
        tifffile.imwrite(src / f"B{i:05d}_A.tif", a)
        tifffile.imwrite(src / f"B{i:05d}_B.tif", b)


def _env() -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONPATH=str(REPO_ROOT))
    env.pop("PIV_ACTIVE_PATHS", None)
    env.pop("PIV_CAMERA", None)
    return env


def _edit_config(root: Path, edit) -> None:
    path = root / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    edit(cfg)
    path.write_text(yaml.safe_dump(cfg))


def _workspace(root: Path, mode: str) -> Path:
    """Workspace with images and a config made from the CLI template."""
    src, base = root / "source", root / "base"
    _write_images(src)
    base.mkdir()
    subprocess.run(
        [sys.executable, "-m", "pivtools_cli.cli", "init"],
        cwd=root,
        env=_env(),
        check=True,
        capture_output=True,
    )

    def edit(cfg):
        cfg["paths"]["base_paths"] = [str(base)]
        cfg["paths"]["source_paths"] = [str(src)]
        cfg["images"]["num_images"] = N_PAIRS
        cfg["batches"]["size"] = 2
        cfg["processing"].update(
            omp_threads=2,
            dask_workers_per_node=1,
            dask_memory_limit="2GB",
            instantaneous=(mode == "instantaneous"),
            ensemble=(mode == "ensemble"),
        )
        for block in ("instantaneous_piv", "ensemble_piv"):
            cfg[block]["window_size"] = [[32, 32], [16, 16]]
            cfg[block]["overlap"] = [50, 50]
            cfg[block]["runs"] = [1, 2]
        cfg["ensemble_piv"]["type"] = ["std", "std"]

    _edit_config(root, edit)
    return root


def _run(root: Path, mode: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pivtools_cli.cli", mode, *extra],
        cwd=root,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=E2E_TIMEOUT_S,
    )


def _out_dir(root: Path, mode: str, base: str = "base") -> Path:
    return root / base / "uncalibrated_piv" / str(N_PAIRS) / "Cam1" / mode


def _manifest(out: Path) -> dict:
    return json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))


def _truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:200])


def _tail(proc: subprocess.CompletedProcess) -> str:
    return (proc.stdout + proc.stderr)[-1500:]


def test_the_subprocesses_import_this_checkout(tmp_path):
    """Guards every test below: the code under test is this worktree's."""
    out = subprocess.run(
        [sys.executable, "-c", "import pivtools_core; print(pivtools_core.__file__)"],
        cwd=tmp_path,
        env=_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert Path(out).resolve().is_relative_to(REPO_ROOT)


@pytest.mark.parametrize("mode", ["instantaneous", "ensemble"])
def test_a_clean_run_leaves_a_complete_manifest(tmp_path, mode):
    root = _workspace(tmp_path, mode)
    proc = _run(root, mode)
    assert proc.returncode == 0, _tail(proc)
    manifest = _manifest(_out_dir(root, mode))
    assert manifest["status"] == "complete"
    assert manifest["n_pairs"] == N_PAIRS
    assert manifest["error"] is None
    assert (root / "base" / manifest["config_snapshot"]).exists()
    if mode == "ensemble":
        assert manifest["passes_completed"] == 2
    else:
        assert manifest["passes_completed"] is None


def test_a_failed_run_leaves_a_failed_manifest_and_exits_nonzero(tmp_path):
    root = _workspace(tmp_path, "instantaneous")
    _truncate(root / "source" / "B00003_B.tif")
    proc = _run(root, "instantaneous")
    assert proc.returncode != 0
    out = _out_dir(root, "instantaneous")
    manifest = _manifest(out)
    assert manifest["status"] == "failed"
    assert manifest["error"]
    # The grid is written before the first pair; the failed pair has no vectors.
    assert (out / "coordinates.mat").exists()
    vector_format = yaml.safe_load((root / "config.yaml").read_text())["images"][
        "vector_format"
    ][0]
    assert not (out / (vector_format % 3)).exists()


def test_a_rerun_is_refused_before_writing_then_overwrite_recomputes(tmp_path):
    root = _workspace(tmp_path, "instantaneous")
    assert _run(root, "instantaneous").returncode == 0
    out = _out_dir(root, "instantaneous")
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}

    second = _run(root, "instantaneous")
    assert second.returncode != 0
    assert "--overwrite" in second.stderr
    assert "Traceback" not in second.stderr
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == before

    third = _run(root, "instantaneous", "--overwrite")
    assert third.returncode == 0, _tail(third)
    manifest = _manifest(out)
    assert manifest["status"] == "complete"
    assert (out / "run_manifest.json").stat().st_mtime_ns > before["run_manifest.json"]


def test_a_rerun_with_a_changed_setting_names_the_key(tmp_path):
    root = _workspace(tmp_path, "instantaneous")
    assert _run(root, "instantaneous").returncode == 0
    _edit_config(root, lambda c: c["instantaneous_piv"].update(overlap=[50, 75]))
    proc = _run(root, "instantaneous")
    assert proc.returncode != 0
    assert "instantaneous_piv.overlap: [50, 50] -> [50, 75]" in proc.stderr


def test_one_failing_dataset_does_not_stop_the_other(tmp_path):
    root = _workspace(tmp_path, "instantaneous")
    src2, base2 = root / "source2", root / "base2"
    _write_images(src2)
    _truncate(src2 / "B00003_B.tif")
    base2.mkdir()

    def two_datasets(cfg):
        cfg["paths"]["source_paths"] = [str(src2), str(root / "source")]
        cfg["paths"]["base_paths"] = [str(base2), str(root / "base")]
        cfg["paths"]["active_paths"] = [0, 1]

    _edit_config(root, two_datasets)
    proc = _run(root, "instantaneous")
    assert proc.returncode != 0
    assert "1 of 2 run unit(s) failed" in proc.stdout + proc.stderr
    assert _manifest(_out_dir(root, "instantaneous", "base2"))["status"] == "failed"
    assert _manifest(_out_dir(root, "instantaneous"))["status"] == "complete"


def _interrupted_after_pass_one(out: Path) -> None:
    """Leave the folder as a run that saved pass 1 and then died."""
    manifest = _manifest(out)
    manifest.update(status="running", passes_completed=1, finished=None)
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_an_ensemble_resume_is_refused_when_a_setting_changed(tmp_path):
    root = _workspace(tmp_path, "ensemble")
    assert _run(root, "ensemble").returncode == 0
    out = _out_dir(root, "ensemble")
    _interrupted_after_pass_one(out)

    def resume_with_new_overlap(cfg):
        cfg["ensemble_piv"]["resume_from_pass"] = 2
        cfg["ensemble_piv"]["overlap"] = [50, 75]

    _edit_config(root, resume_with_new_overlap)
    proc = _run(root, "ensemble")
    assert proc.returncode != 0
    assert "ensemble_piv.overlap: [50, 50] -> [50, 75]" in proc.stderr
    assert _manifest(out)["status"] == "running"


def test_an_ensemble_resume_with_the_same_settings_completes(tmp_path):
    root = _workspace(tmp_path, "ensemble")
    assert _run(root, "ensemble").returncode == 0
    out = _out_dir(root, "ensemble")
    _interrupted_after_pass_one(out)
    _edit_config(root, lambda c: c["ensemble_piv"].update(resume_from_pass=2))
    proc = _run(root, "ensemble")
    assert proc.returncode == 0, _tail(proc)
    manifest = _manifest(out)
    assert manifest["status"] == "complete"
    assert manifest["resumed_from_pass"] == 2
    assert manifest["passes_completed"] == 2


def test_an_ensemble_resume_on_another_version_needs_the_allow_flag(tmp_path):
    root = _workspace(tmp_path, "ensemble")
    assert _run(root, "ensemble").returncode == 0
    out = _out_dir(root, "ensemble")
    _interrupted_after_pass_one(out)
    manifest = _manifest(out)
    manifest["pivtools_version"] = "0.0.1"
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _edit_config(root, lambda c: c["ensemble_piv"].update(resume_from_pass=2))

    refused = _run(root, "ensemble")
    assert refused.returncode != 0
    assert "Code changed since this run started: 0.0.1" in refused.stderr
    assert "--allow-code-change" in refused.stderr
    assert _manifest(out)["status"] == "running"

    allowed = _run(root, "ensemble", "--allow-code-change")
    assert allowed.returncode == 0, _tail(allowed)
    manifest = _manifest(out)
    assert manifest["status"] == "complete"
    assert manifest["resumed_from_pass"] == 2


def test_the_gui_script_entry_prints_the_failure_line(tmp_path):
    """The GUI runs pivtools_core/<mode>.py; its job error is this line."""
    root = _workspace(tmp_path, "instantaneous")
    _truncate(root / "source" / "B00003_B.tif")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "pivtools_core" / "instantaneous.py")],
        cwd=root,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=E2E_TIMEOUT_S,
    )
    assert proc.returncode != 0
    lines = [
        ln for ln in proc.stdout.splitlines() if ln.startswith(FAILURE_LINE_PREFIX)
    ]
    assert len(lines) == 1, _tail(proc)
    assert lines[0].startswith(f"{FAILURE_LINE_PREFIX}RunFailed: 1 of 1 run unit(s)")


@pytest.mark.parametrize(
    "mode,section,keys,value,named",
    [
        (
            "instantaneous",
            "instantaneous_piv",
            ("window_type",),
            "blackman",
            "instantaneous_piv.window_type",
        ),
        (
            "instantaneous",
            "instantaneous_piv",
            ("image_warp_interpolation",),
            "lanczos",
            "instantaneous_piv.image_warp_interpolation",
        ),
        (
            "instantaneous",
            "infilling",
            ("final_pass", "method"),
            "biharmonic",
            "infilling.final_pass",
        ),
        (
            "ensemble",
            "ensemble_piv",
            ("window_type",),
            "gaussiantop",
            "ensemble_piv.window_type",
        ),
        (
            "ensemble",
            "ensemble_piv",
            ("image_warp_interpolation",),
            "lanczos",
            "ensemble_piv.image_warp_interpolation",
        ),
        (
            "ensemble",
            "ensemble_infilling",
            ("final_pass", "method"),
            "biharmonic",
            "ensemble_infilling.final_pass",
        ),
    ],
)
def test_a_removed_option_with_overwrite_leaves_the_folder_untouched(
    tmp_path, mode, section, keys, value, named
):
    """An old config naming a removed value is refused before --overwrite clears."""
    root = _workspace(tmp_path, mode)
    out = _out_dir(root, mode)
    out.mkdir(parents=True)
    (out / "B00001.mat").write_bytes(b"an earlier result")

    def old_value(cfg):
        node = cfg[section]
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value

    _edit_config(root, old_value)
    proc = _run(root, mode, "--overwrite")
    assert proc.returncode != 0
    output = proc.stdout + proc.stderr
    assert named in output and value in output, _tail(proc)
    assert [p.name for p in out.iterdir()] == ["B00001.mat"]
    assert (out / "B00001.mat").read_bytes() == b"an earlier result"
