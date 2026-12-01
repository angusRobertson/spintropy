"""Tests for experiments/imaging/qxspen_kernel.py.

MATLAB's linspace(a, b, 1) returns b, where np.linspace(a, b, 1) returns a. With
one acquisition point the location grid is therefore +FOVy/2 and not -FOVy/2.

Coverage: SCOPE31-PARTIAL - this pins the one-point acquisition grid.
"""

from __future__ import annotations

import numpy as np

from spintropy import qxspen_kernel


class TestSingleAcquisitionPoint:
    """The acquisition grid has one point, at the upper edge of the field of view."""

    def test_the_derivative_in_gamma_carries_the_upper_edge_location(self):
        fov_y = 10.0
        kernel, dk_dgam, _ = qxspen_kernel(fov_y, 2, 1, 1.0, 0.0, 1.0, 0.0)
        # dK_dgam is 1j * yacq * K element by element, so the ratio is 1j * yacq
        np.testing.assert_allclose(dk_dgam[0, :] / kernel[0, :], 1j * fov_y / 2, rtol=1e-12)

    def test_the_sinc_main_lobe_falls_in_the_upper_column(self):
        kernel, _, _ = qxspen_kernel(10.0, 2, 1, 1.0, 0.0, 1.0, 0.0)
        assert abs(kernel[0, 1]) > abs(kernel[0, 0])

    def test_the_linear_phase_is_the_upper_edge_phase(self):
        fov_y = 10.0
        kernel, _, _ = qxspen_kernel(fov_y, 2, 1, 1.0, 0.0, 1.0, 0.0)
        # The integrals are real for bet=0, so the phase of K is that of exp(1j*gam*yacq)
        np.testing.assert_allclose(np.angle(kernel[0, 1]), np.angle(np.exp(1j * fov_y / 2)), atol=1e-12)
