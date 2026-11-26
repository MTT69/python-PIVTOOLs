"""
PIV Runner: Subprocess-based execution for full computational performance.

This module allows Flask to spawn PIV computations as separate subprocesses,
avoiding GIL limitations and keeping the server responsive while maintaining
full access to computational resources.
"""

import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from pivtools_core.config import ACTIVE_PATHS_ENV, Config
from pivtools_core.image_handling.load_images import load_mask_for_camera
from pivtools_core.run_errors import FAILURE_LINE_PREFIX
from pivtools_core.run_manifest import (
    code_identity,
    plan_run_units,
    preflight,
    refuse_overlong_output_paths,
)
from pivtools_core.validation import require_processing_options

# How refusals name the dataset checkboxes of the GUI's Run PIV tab.
RUN_SELECTION = "the Run PIV dataset selection"

# A job's ``state`` in ``get_status``. ``running`` until the process exits, then
# one terminal state taken from the process (never from the log).
STATE_RUNNING = "running"
STATE_COMPLETED = "completed"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"

# Lines of the job log returned with every status poll.
LOG_TAIL_LINES = 20


def active_paths_override(active_paths: Optional[list[int]]) -> Optional[str]:
    """The ``PIV_ACTIVE_PATHS`` value a job started with ``active_paths`` gets.

    None leaves the variable unset, so the job takes the config file's
    ``paths.active_paths``.
    """
    if active_paths is None:
        return None
    return ",".join(str(i) for i in active_paths)


def job_units(cfg: Config, active_paths: Optional[list[int]]) -> list[tuple[int, int]]:
    """(path index, camera) for every dataset and camera a job would process.

    Uses the job's own resolution: ``Config.resolve_active_paths`` on the value
    :meth:`PIVRunner.start_piv_job` passes, and ``cfg.camera_numbers``, which
    ``instantaneous.main`` and ``ensemble.main`` loop over. The request's
    ``cameras`` field is not used by the job, so it is not used here either.
    """
    return [
        (path_idx, camera)
        for path_idx in job_paths(cfg, active_paths)
        for camera in cfg.camera_numbers
    ]


def job_paths(cfg: Config, active_paths: Optional[list]) -> list[int]:
    """The dataset indices a job started with ``active_paths`` processes.

    ``Config.resolve_active_paths``, the job's own resolution, on the request's
    selection. The job receives it as the :func:`active_paths_override` string,
    which is accepted or refused exactly as the list is; the list is passed so
    a refusal names what the user sent, as "the Run PIV dataset selection
    [5]". None is the config file's ``paths.active_paths``, as for the job.
    """
    if active_paths is None:
        return cfg.resolve_active_paths(None)
    return cfg.resolve_active_paths(
        active_paths, label=run_selection_label(active_paths)
    )


def run_selection_label(selection: object) -> str:
    """How a refusal names a dataset selection sent by the GUI.

    The GUI's Run PIV tab holds the dataset checkboxes, so every route that
    takes them (run, clear, check, progress) is named after it.
    """
    if isinstance(selection, (list, tuple)):
        shown = "[" + ", ".join(str(entry) for entry in selection) + "]"
    else:
        shown = repr(selection)
    return f"{RUN_SELECTION} {shown}"


def require_piv_job_inputs(
    cfg: Config,
    active_paths: Optional[list[int]],
    mode: str,
    allow_code_change: bool = False,
) -> None:
    """Refuse, before a PIV job starts, any input the job would refuse.

    The one preflight a job start runs. Each check is the job's own, so a
    refusal here is the one the job would hit, with the same message:

    1. The pair count over the datasets of :func:`job_paths`
       (:meth:`Config.require_frame_pairs`): a ``.pivraw`` run that cannot be
       paired by trigger (``PivrawError``), or strides another image type
       cannot be read with (``PairingStrideError``).
    2. Every camera's mask on every dataset of :func:`job_units`
       (``load_mask_for_camera``): a wrong-size mask, masking on with no
       readable mask file, or rectangular margins that leave no pixel
       (``MaskError``), or a margin that is not a whole number of pixels, 0 or
       more (``MaskingConfigError``). With masking off it loads nothing.

    3. The processing options of ``mode`` the correlators would refuse
       (``require_processing_options``): a removed or misspelt taper, warp
       kernel or infill method, or an unknown filter type
       (``ProcessingOptionError``), or an unknown mode.
    4. On Windows with long paths off, the longest path the job would write in
       each output folder (``run_manifest.refuse_overlong_output_paths``):
       ``RunRefused`` naming every path over 259 characters.
    5. For an ensemble resume (``ensemble_piv.resume_from_pass`` above 0), the
       job's own output-folder preflight (``run_manifest.preflight``), which only
       reads: ``CodeVersionChanged`` when the saved passes came from other code
       (another PIVTOOLs version, or another git commit of the checkout) and
       ``allow_code_change`` is False, ``RunRefused`` for any other refusal.

    The checks cover the same datasets, the ones the job will process. All these
    errors are bad input, answered 400 with their message
    (``pivtools_gui.errors.BAD_INPUT_ERRORS``), except ``CodeVersionChanged``,
    which the Run PIV route answers itself so the GUI can ask to continue.
    """
    require_processing_options(cfg, (mode,))
    paths = job_paths(cfg, active_paths)
    cfg.require_frame_pairs(paths)
    for path_idx, camera in job_units(cfg, active_paths):
        load_mask_for_camera(camera, cfg, source_path_idx=path_idx)
    units = plan_run_units(cfg, mode, paths=paths)
    refuse_overlong_output_paths(cfg, mode, units)
    if mode == "ensemble" and cfg.ensemble_resume_from_pass > 0:
        preflight(
            units,
            mode="ensemble",
            resume_from_pass=cfg.ensemble_resume_from_pass,
            overwrite=False,
            num_passes=cfg.ensemble_num_passes,
            code=code_identity(),
            allow_code_change=allow_code_change,
        )


def failure_from_log(log_file: Path) -> Optional[str]:
    """The reason a PIV job failed, as the run reported it in its log.

    The entry points print one line starting with ``FAILURE_LINE_PREFIX`` when
    they fail (``pivtools_core.run_errors.run_as_script``); the last such line is
    the job's error, without the prefix. None when the log holds none.

    Raises:
        OSError: the log cannot be read.
    """
    reason = None
    with open(log_file, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(FAILURE_LINE_PREFIX):
                reason = line[len(FAILURE_LINE_PREFIX) :].rstrip("\r\n")
    return reason


class PIVProcess:
    """Manages a single PIV computation subprocess."""

    def __init__(self, process: subprocess.Popen, job_id: str, log_file: Path):
        self.process = process
        self.job_id = job_id
        self.log_file = log_file
        self.start_time = datetime.now()
        self.end_time: Optional[datetime] = None
        self.return_code: Optional[int] = None
        self.cancelled = False
        self._outcome: Optional[tuple] = None
        self._monitor_thread: Optional[threading.Thread] = None

    def is_running(self) -> bool:
        """Check if the process is still running."""
        if self.process.poll() is None:
            return True
        # Process has terminated
        if self.return_code is None:
            self.return_code = self.process.returncode
            self.end_time = datetime.now()
        return False

    def cancel(self) -> bool:
        """Terminate the PIV process; True when it was running and has ended.

        ``cancelled`` is set only once the process has ended, so a failed
        terminate does not mark the job cancelled.
        """
        if not self.is_running():
            return False
        try:
            self.process.terminate()
            # Give it 5 seconds to terminate gracefully
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Force kill if it doesn't terminate
                self.process.kill()
                self.process.wait()
        except Exception as e:
            logger.error(f"Error cancelling PIV job {self.job_id}: {e}")
            return False
        self.cancelled = True
        self.return_code = self.process.returncode
        self.end_time = datetime.now()
        logger.info(f"PIV job {self.job_id} cancelled")
        return True

    def outcome(self, is_running: bool) -> tuple:
        """``(state, error)``: ``running``, then the job's terminal state.

        Decided once the process has ended, from the process and the log:

        - the log holds the run's failure line: ``failed`` with that line, even
          when the job was also cancelled (the failure came first);
        - otherwise a cancel the GUI asked for: ``cancelled``;
        - otherwise exit code 0: ``completed``;
        - otherwise ``failed``, saying the process exited with its code without
          reporting a reason (killed, out of memory, or crashed in native code).

        Raises:
            OSError: the log of an ended job cannot be read.
        """
        if is_running:
            return STATE_RUNNING, None
        if self._outcome is None:
            reason = failure_from_log(self.log_file) if self.log_file.exists() else None
            if reason is not None:
                self._outcome = (STATE_FAILED, reason)
            elif self.cancelled:
                self._outcome = (STATE_CANCELLED, None)
            elif self.return_code == 0:
                self._outcome = (STATE_COMPLETED, None)
            else:
                self._outcome = (
                    STATE_FAILED,
                    f"the PIV process exited with code {self.return_code} without "
                    "reporting an error (killed, out of memory, or crashed); see "
                    "the log",
                )
        return self._outcome

    def get_status(self) -> dict:
        """Get current status information.

        ``state`` is the job's state and ``error`` the failed job's error line
        (see :meth:`outcome`).

        Raises:
            OSError: the log of an ended, failed job cannot be read for its error.
        """
        is_running = self.is_running()
        state, error = self.outcome(is_running)
        elapsed = ((self.end_time or datetime.now()) - self.start_time).total_seconds()

        # Try to read recent log lines
        log_tail = []
        if self.log_file.exists():
            try:
                with open(self.log_file, "r") as f:
                    log_tail = f.readlines()[-LOG_TAIL_LINES:]
            except Exception as e:
                logger.warning(f"Could not read log file: {e}")

        return {
            "job_id": self.job_id,
            "running": is_running,
            "state": state,
            "error": error,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "elapsed_seconds": elapsed,
            "return_code": self.return_code,
            "log_file": str(self.log_file),
            "log_tail": log_tail,
        }


class PIVRunner:
    """Manages PIV subprocess execution and tracking."""

    def __init__(self, project_root: Path, config_dir: Optional[Path] = None):
        self.project_root = project_root
        self.config_dir = config_dir or Path.cwd()  # Directory containing config.yaml
        self.log_dir = project_root / "logs" / "piv_runs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.active_jobs: dict[str, PIVProcess] = {}
        self._lock = threading.Lock()
        # Held from the busy check until the new job is registered, so two
        # requests cannot both start a job.
        self._start_lock = threading.Lock()

    def _generate_job_id(self) -> str:
        """Generate a unique job ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"piv_{timestamp}"

    def _get_python_executable(self) -> str:
        """Get the Python executable - inherits from current environment."""
        return sys.executable

    def start_piv_job(
        self,
        cameras: Optional[list[int]] = None,
        source_path_idx: int = 0,
        base_path_idx: int = 0,
        active_paths: Optional[list[int]] = None,
        config_overrides: Optional[dict] = None,
        mode: str = "instantaneous",
        allow_code_change: bool = False,
    ) -> dict:
        """
        Start a new PIV computation job as a subprocess.

        Runs instantaneous.py or ensemble.py based on mode. The active_paths
        parameter can be used to override which source/base path pairs to process.

        Parameters
        ----------
        cameras : list[int], optional
            List of camera numbers to process (future feature).
        source_path_idx : int
            Index of source path to use from config (legacy, use active_paths instead).
        base_path_idx : int
            Index of base path to use from config (legacy, use active_paths instead).
        active_paths : list[int], optional
            List of path indices to process. If provided, overrides config.yaml's
            active_paths setting via PIV_ACTIVE_PATHS environment variable.
        config_overrides : dict, optional
            Configuration overrides to apply before running (future feature).
        mode : str
            PIV mode: "instantaneous" or "ensemble". Defaults to "instantaneous".
        allow_code_change : bool
            Ensemble only: start the script with ``--allow-code-change``, so a
            resume may join passes saved by another PIVTOOLs version.

        Returns
        -------
        dict
            Job information including job_id and status. ``status`` is
            ``"busy"`` (nothing started) while another PIV job is running: two
            jobs would compete for the machine and could write the same
            folders.
        """
        with self._start_lock:
            with self._lock:
                running = [jid for jid, p in self.active_jobs.items() if p.is_running()]
            if running:
                return {
                    "status": "busy",
                    "message": (
                        f"PIV job {running[0]} is still running. Wait for it to "
                        "finish, or cancel it, before starting another."
                    ),
                }
            return self._launch(active_paths, mode, allow_code_change)

    def _launch(
        self, active_paths: Optional[list[int]], mode: str, allow_code_change: bool
    ) -> dict:
        """Start the job's subprocess and register it (``start_piv_job``'s work)."""
        job_id = self._generate_job_id()
        log_file = self.log_dir / f"{job_id}.log"

        # Build command - select script based on mode
        python_exe = self._get_python_executable()
        if mode == "ensemble":
            script_path = self.project_root / "pivtools_core" / "ensemble.py"
        else:
            script_path = self.project_root / "pivtools_core" / "instantaneous.py"
        cmd = [python_exe, str(script_path)]
        if mode == "ensemble" and allow_code_change:
            cmd.append("--allow-code-change")

        # Open log file
        log_handle = open(log_file, "w", buffering=1)  # Line buffered

        # Set up environment with PYTHONPATH to allow imports
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.project_root)

        # Pass active paths via environment variable if specified
        override = active_paths_override(active_paths)
        if override is not None:
            env[ACTIVE_PATHS_ENV] = override
            logger.info(f"Setting {ACTIVE_PATHS_ENV}={override}")

        try:
            # Start subprocess
            process = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(self.config_dir),  # Use the config directory
                env=env,  # Use modified environment
            )

            piv_process = PIVProcess(process, job_id, log_file)

            with self._lock:
                self.active_jobs[job_id] = piv_process

            logger.info(f"Started PIV job {job_id} with PID {process.pid}")

            # Start a monitoring thread to clean up when done
            def monitor():
                process.wait()
                log_handle.close()
                logger.info(
                    f"PIV job {job_id} completed with return code {process.returncode}"
                )

            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()
            piv_process._monitor_thread = monitor_thread

            return {
                "status": "started",
                "job_id": job_id,
                "pid": process.pid,
                "log_file": str(log_file),
            }

        except Exception as e:
            log_handle.close()
            logger.error(f"Failed to start PIV job: {e}")
            return {"status": "error", "message": str(e)}

    def get_job_status(self, job_id: str) -> Optional[dict]:
        """Get status of a specific job."""
        with self._lock:
            piv_process = self.active_jobs.get(job_id)
            if piv_process:
                return piv_process.get_status()
        return None

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job."""
        with self._lock:
            piv_process = self.active_jobs.get(job_id)
            if piv_process:
                return piv_process.cancel()
        return False

    def list_jobs(self) -> list[dict]:
        """List all tracked jobs."""
        with self._lock:
            return [p.get_status() for p in self.active_jobs.values()]

    def cleanup_finished_jobs(self, keep_recent: int = 10):
        """Remove finished jobs from tracking, keeping only recent ones."""
        with self._lock:
            finished = [
                (jid, p) for jid, p in self.active_jobs.items() if not p.is_running()
            ]
            # Sort by end time
            finished.sort(key=lambda x: x[1].end_time or datetime.min, reverse=True)
            # Remove all but the most recent
            for jid, _ in finished[keep_recent:]:
                del self.active_jobs[jid]


# Global runner instance
_runner: Optional[PIVRunner] = None


def get_runner(
    project_root: Optional[Path] = None, config_dir: Optional[Path] = None
) -> PIVRunner:
    """Get or create the global PIV runner instance."""
    global _runner
    if _runner is None:
        if project_root is None:
            # Try to infer from current file location
            project_root = Path(__file__).parent.parent
        if config_dir is None:
            config_dir = Path.cwd()  # Capture the directory where the GUI is running
        _runner = PIVRunner(project_root, config_dir)
    return _runner
