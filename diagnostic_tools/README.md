# diagnostic_tools

Tracked one-off diagnostic scripts: probes, measurements and checks whose result a
decision, a test tolerance or a report cites, so the evidence can be re-run later.
`manual_tools/` beside it is git-ignored scratch; a script moves here once something
depends on it.

## Rules for a script in this folder

- Takes the dataset location, the output directory and every knob from `argparse`,
  with defaults for the case it was written for. No path is hard-coded in the body.
  Absolute defaults point at data folders (`D:\PIVTOOLS_data\...`), never at a
  checkout; repo-relative outputs (figures) are built from the script's own location.
- States in its module docstring what it measures, which production functions it
  drives, what it needs that is not on `main` (a branch, a prototype build), and where
  its last outputs are.
- Passes the repo's `pre-commit` hooks like any other tracked file.
- Is not imported by the package or by tests, and is not installed (the setuptools
  package list covers `pivtools_*` only).

Run a script from the repo root so the package imports from the checkout:

```
env\Scripts\python.exe diagnostic_tools\<script>.py --help
```

## Contents

| Script | Measures | Needs |
|---|---|---|
| `quintic_floor_psd_match.py` | Analytic `bspline5` coloured noise floor against white noise warped by the quintic B-spline (prototype warp and scipy) | branch `feature/quintic-kspace-floor`, the prototype warp build `libprotowarp.dll` |
| `quintic_floor_ensemble_downstream.py` | Ensemble k-space stresses on a known-stress synthetic ensemble, quintic warp with the right and the wrong floor kernel | branch `feature/quintic-kspace-floor`, the prototype warp build `libprotowarp.dll` |
