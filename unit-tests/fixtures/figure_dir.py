"""Where a test's ``--make-figures`` debug figures are written: the main checkout's ``figures/debug``.

A test run from a linked git worktree would otherwise write into the worktree, whose folder is
deleted with it. Every worktree shares the main checkout's git directory (``git rev-parse
--git-common-dir``), so its parent is the main checkout wherever the tests run from.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def debug_figure_dir() -> Path:
    """The main checkout's ``figures/debug`` (created). Raises if git cannot name the checkout."""
    try:
        found = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or exc
        raise RuntimeError(
            f"--make-figures needs a git checkout to find figures/debug: {detail}"
        ) from exc
    directory = Path(found.stdout.strip()).parent / "figures" / "debug"
    directory.mkdir(parents=True, exist_ok=True)
    return directory
