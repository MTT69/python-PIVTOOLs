"""Verifier checks for the generators behind the accuracy tests (``accuracy_fields.py``).

If these fail, no accuracy test above them means anything.
"""

from __future__ import annotations

import numpy as np
import pytest
from accuracy_fields import AsymmetricField, render_particles_integrated

pytestmark = pytest.mark.accuracy

# Pixel average against a 41 x 41 midpoint quadrature, relative to the image peak. The
# midpoint rule's own error at sigma 0.625 is ~(1/41)^2 / 24 / sigma^2 ~ 6e-5; measured
# 7.2e-5 (sigma 0.625) and 3.6e-5 (sigma 1.0) on 2026-11-16.
QUADRATURE_REL_TOL = 2e-4
QUADRATURE_POINTS = 41
# Centroid of one particle against where it was put [px]; measured 1.4e-4 px at
# sigma 0.625.
CENTROID_TOL_PX = 1e-3
# A vertical flip or a sign error of the field must exceed this RMS [px], 10 x the 0.05 px
# accuracy target, so the end-to-end tests can see either fault.
FAULT_RMS_PX = 0.5


@pytest.mark.parametrize("sigma", [0.625, 1.0])
def test_integrated_renderer_matches_quadrature(sigma):
    rng = np.random.default_rng(3)
    n = 12
    x, y, amp = rng.uniform(8, 24, n), rng.uniform(8, 24, n), rng.uniform(0.8, 1.0, n)
    q = (np.arange(QUADRATURE_POINTS) + 0.5) / QUADRATURE_POINTS - 0.5
    jj, ii = np.meshgrid(np.arange(32.0), np.arange(32.0))
    ref = np.zeros((32, 32))
    for qx in q:
        for qy in q:
            for k in range(n):
                ref += amp[k] * np.exp(
                    -((jj + qx - x[k]) ** 2 + (ii + qy - y[k]) ** 2) / (2 * sigma**2)
                )
    ref /= q.size**2
    img = render_particles_integrated((32, 32), x, y, amp, sigma)
    assert np.abs(img - ref).max() / ref.max() < QUADRATURE_REL_TOL


@pytest.mark.parametrize("sigma", [0.625, 1.0])
def test_particle_centroid_is_where_it_was_put(sigma):
    shape = (64, 64)
    img = render_particles_integrated(
        shape, np.array([20.3]), np.array([30.7]), np.array([1.0]), sigma
    )
    yy, xx = np.mgrid[0:64, 0:64]
    assert abs((img * xx).sum() / img.sum() - 20.3) < CENTROID_TOL_PX
    assert abs((img * yy).sum() / img.sum() - 30.7) < CENTROID_TOL_PX


def test_field_is_asymmetric_and_gradients_are_its_derivatives():
    f = AsymmetricField((384, 512))
    y, x = np.linspace(0, 383, 2000), np.linspace(0, 511, 2000)
    assert np.sqrt(np.mean((f.ux(y) - f.ux(y[::-1])) ** 2)) > FAULT_RMS_PX
    assert np.sqrt(np.mean((f.uy(x) + f.uy(x)) ** 2)) > FAULT_RMS_PX
    assert np.sqrt(np.mean((f.uy(x) - f.uy(x[::-1])) ** 2)) > FAULT_RMS_PX
    # non-monotonic: needed to separate a coordinate slip from a displacement-dependent
    # bias in coordinate_offset_estimate
    assert np.sign(f.dux_dy(y)).min() < 0 < np.sign(f.dux_dy(y)).max()
    assert np.sign(f.duy_dx(x)).min() < 0 < np.sign(f.duy_dx(x)).max()
    h = 1e-4
    assert np.allclose(f.dux_dy(y), (f.ux(y + h) - f.ux(y - h)) / (2 * h), atol=1e-7)
    assert np.allclose(f.duy_dx(x), (f.uy(x + h) - f.uy(x - h)) / (2 * h), atol=1e-7)
