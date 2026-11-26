"""
Interpolation Kernel Noise PSD for Predictor-Aware K-Space Fitting

Computes the noise power spectral density (PSD) introduced by image
interpolation during predictor warping. When images are warped by a
sub-pixel displacement, the interpolation kernel acts as a low-pass filter
on the noise. The shape of this filter depends on the fractional pixel
displacement and the kernel type.

The noise PSD is computed analytically from the Discrete-Time Fourier
Transform (DTFT) of the interpolation kernel weights:

    P_noise(kx, ky) = |H(kx, fx)|^2 * |H(ky, fy)|^2

where H(k, f) is the 1D DTFT of the kernel at wavenumber k for fractional
displacement f. The 2D factorization is exact because both kernels are
separable.

Supported kernels:
    - Bicubic (Keys a=-0.75, 4-tap): matches fused_warp.c interp_mode=0
    - Lanczos-3 (6-tap windowed sinc): matches fused_warp.c interp_mode=1
    - Lanczos-4 (8-tap windowed sinc): weights only (lanczos4_weights), for the
      k-space floor's tap model; matches fused_warp.c interp_mode=2

Key property: At f=0 (integer displacement / pass 0), all weight is on one
tap, so H(k)=1 and P_noise=1 everywhere — seamlessly reduces to flat white
noise. No pass-index gating needed.
"""

import numpy as np

# =============================================================================
# Bicubic kernel (Keys a=-0.75, 4-tap) — matches fused_warp.c line 27
# =============================================================================

BICUBIC_A = -0.75


def bicubic_weights(f, a=BICUBIC_A):
    """Compute the 4 weights of Keys' bicubic kernel for fractional shift f.

    Parameters
    ----------
    f : float
        Fractional position within the central interval, in [0, 1).
    a : float
        Keys kernel parameter. Default -0.75 (matches cv2.INTER_CUBIC
        and fused_warp.c).

    Returns
    -------
    tuple of 4 floats
        (w[-1], w[0], w[1], w[2]) — weights for the 4 surrounding pixels.
    """
    f2 = f * f
    f3 = f2 * f
    w_m1 = a * f3 - 2 * a * f2 + a * f
    w_0 = (a + 2) * f3 - (a + 3) * f2 + 1.0
    w_1 = -(a + 2) * f3 + (2 * a + 3) * f2 - a * f
    w_2 = -a * f3 + a * f2
    return w_m1, w_0, w_1, w_2


def bicubic_dtft(k, f):
    """DTFT of the bicubic kernel at wavenumber k for fractional shift f.

    H(k, f) = w[-1]*e^{+i2pi*k} + w[0] + w[1]*e^{-i2pi*k} + w[2]*e^{-i4pi*k}

    Tap offsets relative to floor(position): [-1, 0, +1, +2].

    Parameters
    ----------
    k : array_like
        Wavenumber in cycles/pixel, range [-0.5, 0.5].
    f : float
        Fractional pixel displacement in [0, 0.5].

    Returns
    -------
    H : complex ndarray
        Frequency response of the kernel.
    """
    w_m1, w_0, w_1, w_2 = bicubic_weights(f)
    twopik = 2.0 * np.pi * k
    return (
        w_m1 * np.exp(1j * twopik)
        + w_0
        + w_1 * np.exp(-1j * twopik)
        + w_2 * np.exp(-2j * twopik)
    )


# =============================================================================
# Lanczos kernels (windowed sinc, normalised) — match fused_warp.c interp_mode
# 1 (Lanczos-3, 6 taps) and 2 (Lanczos-4, 8 taps)
# =============================================================================


def _lanczos_single_weight(t, a):
    """Single Lanczos-a weight: sinc(t)*sinc(t/a) for |t|<a, else 0."""
    t = float(t)
    if abs(t) < 1e-12:
        return 1.0
    if abs(t) >= a:
        return 0.0
    pi_t = np.pi * t
    return (np.sin(pi_t) / pi_t) * (np.sin(pi_t / a) / (pi_t / a))


def _lanczos_weights(f, a):
    """The 2a Lanczos-a weights at taps -(a-1) .. +a from floor, divided by their sum."""
    raw = [_lanczos_single_weight(f - d, a) for d in range(-(a - 1), a + 1)]
    s = sum(raw)
    return tuple(w / s for w in raw)


def lanczos3_weights(f):
    """Compute the 6 weights of Lanczos-3 kernel for fractional shift f.

    Taps at offsets [-2, -1, 0, +1, +2, +3] relative to floor(position).

    Parameters
    ----------
    f : float
        Fractional position within the central interval, in [0, 1).

    Returns
    -------
    tuple of 6 floats
        Normalized weights (sum = 1).
    """
    return _lanczos_weights(f, 3)


def lanczos4_weights(f):
    """Compute the 8 weights of the Lanczos-4 kernel for fractional shift f.

    Taps at offsets [-3, ..., +4] relative to floor(position).

    Parameters
    ----------
    f : float
        Fractional position within the central interval, in [0, 1).

    Returns
    -------
    tuple of 8 floats
        Normalized weights (sum = 1).
    """
    return _lanczos_weights(f, 4)


def lanczos3_dtft(k, f):
    """DTFT of the Lanczos-3 kernel at wavenumber k for fractional shift f.

    H(k, f) = sum of 6 weighted complex exponentials at offsets [-2,-1,0,+1,+2,+3].

    Parameters
    ----------
    k : array_like
        Wavenumber in cycles/pixel, range [-0.5, 0.5].
    f : float
        Fractional pixel displacement in [0, 0.5].

    Returns
    -------
    H : complex ndarray
        Frequency response of the kernel.
    """
    weights = lanczos3_weights(f)
    offsets = (-2, -1, 0, 1, 2, 3)
    twopik = 2.0 * np.pi * k
    H = np.zeros_like(k, dtype=complex)
    for w, d in zip(weights, offsets, strict=True):
        H += w * np.exp(-1j * d * twopik)
    return H


# =============================================================================
# Unified API
# =============================================================================

# kernel name -> 1-D DTFT, the kernels compute_noise_psd_2d models
NOISE_PSD_DTFT = {"bicubic": bicubic_dtft, "lanczos3": lanczos3_dtft}


def compute_noise_psd_2d(K_X, K_Y, f_x, f_y, kernel="bicubic"):
    """Compute 2D noise PSD from interpolation kernel DTFT.

    P_noise(kx, ky) = |H(kx, fx)|^2 * |H(ky, fy)|^2

    At f_x = f_y = 0 (no warping / pass 0), P_noise = 1.0 everywhere.

    Parameters
    ----------
    K_X, K_Y : ndarray
        2D wavenumber grids (cycles/pixel, centered), range [-0.5, 0.5].
    f_x, f_y : float
        Fractional pixel displacements (distance to nearest integer, 0..0.5).
    kernel : str
        'bicubic' or 'lanczos3' (``NOISE_PSD_DTFT``). Lanczos-4 has no transfer
        function here: this path feeds only the dormant closed-form k-space fitter;
        the production floor (``kspace_floor_psd``) models every warp kernel.

    Returns
    -------
    P_noise : ndarray
        2D noise power spectral density, same shape as K_X.

    Raises
    ------
    ValueError
        If ``kernel`` is not in ``NOISE_PSD_DTFT``.
    """
    if kernel not in NOISE_PSD_DTFT:
        raise ValueError(
            f"No noise-PSD transfer function for kernel '{kernel}'. "
            f"Modelled: {tuple(NOISE_PSD_DTFT)}."
        )
    dtft_fn = NOISE_PSD_DTFT[kernel]
    H_x = dtft_fn(K_X, f_x)
    H_y = dtft_fn(K_Y, f_y)
    return (np.abs(H_x) ** 2) * (np.abs(H_y) ** 2)


def frac_distance(x):
    """Distance to nearest integer: 0 at integers, 0.5 at half-pixels.

    Parameters
    ----------
    x : float or array_like
        Position(s) in pixels.

    Returns
    -------
    float or ndarray
        Fractional distance in [0, 0.5].
    """
    return np.abs(x - np.round(x))
