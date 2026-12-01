"""Tests for kernel/plotting/contspacing.py.

With one contour, MATLAB's linspace(0, 1, 1) returns 1, so the single level sits at the upper fraction of the
range, delta(2) for positive levels and delta(4) for negative ones. np.linspace(0, 1, 1) returns 0.

Coverage: SCOPE31-PARTIAL - this pins the one-contour case and a three-contour case.
"""

from __future__ import annotations

import numpy as np

from spintropy import contspacing


class TestContourLevels:
    """Levels run from the lower to the upper fraction, as smax*delta and smin*delta."""

    def test_one_contour_sits_at_the_upper_fraction(self):
        all_conts, pos_conts, neg_conts = contspacing(10, -4, [0.1, 0.3, 0.2, 0.4], 2, 'both', 1)
        np.testing.assert_allclose(all_conts, [-1.6, 3.0], rtol=1e-14)
        np.testing.assert_allclose(pos_conts, [3.0], rtol=1e-14)
        np.testing.assert_allclose(neg_conts, [-1.6], rtol=1e-14)

    def test_three_linear_contours_span_the_fractions(self):
        _, pos_conts, neg_conts = contspacing(10, -4, [0.1, 0.3, 0.2, 0.4], 1, 'both', 3)
        np.testing.assert_allclose(pos_conts, [1.0, 2.0, 3.0], rtol=1e-14)
        np.testing.assert_allclose(neg_conts, [-0.8, -1.2, -1.6], rtol=1e-14)
