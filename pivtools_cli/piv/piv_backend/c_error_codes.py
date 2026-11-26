"""Names of the error codes the C correlation libraries return.

The codes are the ``ERROR_*`` defines of ``pivtools_cli/lib/common.h``; 0 is
success. Both correlators name a failed call's code with :func:`describe_c_error`,
and a unit test keeps this table equal to the header.
"""

from pivtools_core.run_errors import EnsembleCorrelationError

# Returned by the fused image warp for an interp_mode not in WARP_KERNEL_MODES.
ERROR_BAD_INTERP_MODE = 32

C_ERROR_NAMES: dict[int, str] = {
    1: "ERROR_NOMEM (out of memory)",
    2: "ERROR_NOPLAN_FWD (FFT forward plan failed)",
    4: "ERROR_NOPLAN_BWD (FFT backward plan failed)",
    8: "ERROR_NOPLAN (general plan error)",
    9: "ERROR_OUT_OF_BOUNDS (array access out of bounds)",
    16: "ERROR_BAD_NO_DATA_ARGS (missing-pixel fraction outside [0, 1) or no "
    "dropped-window output)",
    ERROR_BAD_INTERP_MODE: "ERROR_BAD_INTERP_MODE (image-warp interp_mode not 0, 1 or 2)",
    64: "ERROR_WINDOW_TOO_SMALL (an instantaneous window is under 5 px on an axis, "
    "too small for the peak search region)",
}


def describe_c_error(code: int) -> str:
    """The name and meaning of a non-zero C error code, or "unknown C error code N"."""
    return C_ERROR_NAMES.get(code, f"unknown C error code {code}")


def require_c_success(error_code: int, pass_idx: int, call: str) -> None:
    """Raise when an ensemble C call returned an error code.

    A non-zero code means the C call stopped before filling its planes, so the
    batch (or the pass's background term) must not be used.

    Parameters
    ----------
    error_code : int
        The C call's return value.
    pass_idx : int
        0-based pass index, named 1-based in the message.
    call : str
        What the C call computes, for the message.

    Raises
    ------
    EnsembleCorrelationError
        Naming the pass, the call and the code.
    """
    if error_code != 0:
        raise EnsembleCorrelationError(
            f"Pass {pass_idx + 1}: {call} returned C error code {error_code}: "
            f"{describe_c_error(error_code)}"
        )
