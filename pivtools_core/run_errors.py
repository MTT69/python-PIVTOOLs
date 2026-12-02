"""Exceptions that end a PIV run because its result would be wrong or missing.

Each one is raised where the fault is found (a Dask worker or the client) and
propagates out of ``instantaneous.main`` / ``ensemble.main``, so the process exits
non-zero. A caller that records a failed run unit catches them by type.

Exceptions raised on a Dask worker reach the client by pickling, which rebuilds
the exception from ``self.args``. Every class here therefore keeps its whole
state in ``args`` (plain message classes) or defines ``__reduce__``. Every fact
the user needs is in the message itself, because the message is what a run
manifest, the CLI and the GUI's log tail record; the chained ``__cause__``
(which distributed carries to the client) is kept for the traceback only.
"""

from __future__ import annotations

import math


class EnsembleCorrelationError(RuntimeError):
    """An ensemble batch could not be preprocessed or correlated.

    The message names the pass, the stage and the original error or C error
    code. The batch is not counted: its planes were never filled.
    """


class PairCountError(RuntimeError):
    """An ensemble sweep accumulated a different number of pairs than the run has.

    The ensemble result is labelled with ``config.num_frame_pairs``; a sweep that
    summed fewer (or more) pairs would be finalised as if it held them all.
    """


class EmptyResultError(RuntimeError):
    """A PIV result with no passes reached a writer.

    Nothing is written: a result with no passes holds no measurement, and the
    caller must not record a file that does not exist.
    """


class EmptyVectorFieldError(RuntimeError):
    """Every correlated vector of one instantaneous pair is invalid in a pass.

    Infilling has no donor point, and the pair would be written as a field with
    no measurement. ``reasons`` counts the pair's invalid vectors by NaN reason,
    because a threshold that rejects every vector is as common a cause as a
    blank or unreadable frame.

    The correlator sees only its batch, so it raises with ``batch_index`` (the
    pair's slot in the batch) and ``pair=None``; the caller that knows the
    batch's first pair number names the pair with :meth:`with_pair`. ``pair`` is
    the run's 1-based pair number, also the number in the output file name.
    """

    def __init__(
        self,
        batch_index: int,
        pass_number: int,
        n_vectors: int,
        reasons: str,
        pair: int | None = None,
    ) -> None:
        self.batch_index = batch_index
        self.pass_number = pass_number
        self.n_vectors = n_vectors
        self.reasons = reasons
        self.pair = pair
        where = f"pair {pair}" if pair is not None else f"batch slot {batch_index}"
        super().__init__(
            f"{where}: all {n_vectors} vectors invalid in pass {pass_number} "
            f"({reasons}); infilling has no donor point. Likely causes: a blank "
            "or unreadable frame, or an outlier or peak-fit setting that rejects "
            "every vector"
        )

    def with_pair(self, first_pair: int) -> EmptyVectorFieldError:
        """The same error, naming the pair in a batch whose first pair is ``first_pair``."""
        return EmptyVectorFieldError(
            batch_index=self.batch_index,
            pass_number=self.pass_number,
            n_vectors=self.n_vectors,
            reasons=self.reasons,
            pair=first_pair + self.batch_index,
        )

    def __reduce__(self):
        return (
            type(self),
            (
                self.batch_index,
                self.pass_number,
                self.n_vectors,
                self.reasons,
                self.pair,
            ),
        )


class EmptyPassError(RuntimeError):
    """An ensemble pass has no valid vector among its correlated windows.

    Infilling has no donor point, so neither a predictor for the next pass nor
    a result exists. The message names the camera, the pass and the windows'
    NaN reasons.
    """


class BlankPairError(ValueError):
    """A frame of a pair is constant: no finite pixel, or one value in all of them.

    A constant frame has no particle image to correlate. Instantaneous PIV would
    give a field with no valid vector; ensemble PIV would add an empty
    correlation to its sums while counting the pair. ``pair`` is the run's 1-based
    pair number (the number in its output file name), ``location`` the file, or
    the container and frame index, the frame was read from. ``value`` is the
    frame's one finite value, NaN when it has none.
    """

    def __init__(
        self, pair: int, camera: int, frame: str, value: float, location: str
    ) -> None:
        self.pair = pair
        self.camera = camera
        self.frame = frame
        self.value = value
        self.location = location
        what = (
            "no finite pixel"
            if math.isnan(value)
            else f"every finite pixel is {value:g}"
        )
        super().__init__(
            f"pair {pair} of camera {camera}: frame {frame} ({location}) is "
            f"constant ({what}); a constant frame has no particle image to correlate"
        )

    def __reduce__(self):
        return (
            type(self),
            (self.pair, self.camera, self.frame, self.value, self.location),
        )


class WorkerDiedError(RuntimeError):
    """A Dask worker died, or the cluster lost the work a task needed.

    Raised on the client in place of Dask's ``KilledWorker``,
    ``FutureCancelledError`` or ``NoValidWorkerError``, whose messages do not say
    that a process died. The message names the step that was waiting and the
    original Dask error.
    """


class RunRefused(ValueError):
    """A run would write into an output folder holding results it must not mix with.

    Raised before the cluster starts and before anything is written. The message
    names every refused folder, why, and what resolves it (``--overwrite``, the
    GUI's overwrite dialog, or ``ensemble_piv.resume_from_pass``). A ValueError,
    so the CLI reports it as a user-facing error without a traceback.
    """


class CodeVersionChanged(RunRefused):
    """An ensemble resume would join passes computed by other code.

    Other code is another PIVTOOLs version, or another git commit of the checkout
    the package runs from. Raised by the preflight only when every refused folder
    is refused for this reason alone, so allowing the change
    (``--allow-code-change``, or the GUI's "Continue?") lets the run start.
    ``old`` and ``new`` show the code that saved the passes and the code running
    now, as ``0.7.0 (a1b2c3d)`` (version and short commit) or ``0.7.0`` (no
    checkout); the message names both and the folders.
    """

    def __init__(self, message: str, old: str, new: str) -> None:
        self.old = old
        self.new = new
        super().__init__(message)

    def __reduce__(self):
        return (type(self), (str(self), self.old, self.new))


class RunFailed(RuntimeError):
    """One or more run units (one dataset, one camera) failed.

    The other units were run to the end. The message names every failed unit
    with its error, and each failed unit's ``run_manifest.json`` says ``failed``.
    """


# The PIV entry points, run as scripts by the GUI's job runner, print one line
# starting with this prefix when they fail. The runner reads the last such line of
# the job log as the job's error (``pivtools_gui.piv_runner``).
FAILURE_LINE_PREFIX = "PIV RUN FAILED: "


def failure_line(exc: BaseException) -> str:
    """The one log line that reports ``exc`` as the reason a run failed.

    Multi-line messages are joined with `` | `` so the reason survives as one
    line. A ``SystemExit`` with a non-zero code has no message of its own (the
    entry points exit that way after logging the configuration errors).
    """
    if isinstance(exc, SystemExit):
        reason = f"exited with code {exc.code}; the reason is logged above"
    else:
        text = " | ".join(part.strip() for part in str(exc).splitlines() if part)
        reason = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return FAILURE_LINE_PREFIX + reason


def run_as_script(main) -> None:
    """Run an entry point's ``main()`` as a script, reporting a failure in one line.

    The exception is re-raised unchanged, so the traceback is printed and the
    process exits non-zero. A ``SystemExit`` with code 0 or None is a clean exit
    and prints nothing.
    """
    try:
        main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            print(failure_line(exc), flush=True)
        raise
    except BaseException as exc:
        print(failure_line(exc), flush=True)
        raise
