"""Parity tests for kernel/optimcon/cubic_interp.py.

Ground truth is MATLAB R2025b running ``kernel/optimcon/cubic_interp.m``.
Every number in ``MATLAB_CASES`` below was printed by
MATLAB with ``%.17g`` on the argument tuple beside it -- none of them was
computed here.

Two things in this function are an ORDERING rather than a number, and both are
pinned:

* the candidate set is ``[min(bounds), interior roots, max(bounds)]`` and
  ``[fx,k]=max(...)`` takes the FIRST maximum, so a tie resolves towards
  ``min(bounds)``;
* ``bounds`` is not sorted -- ``min``/``max`` are taken over it -- so the
  anchors may be given in either order and the boundaries may lie outside the
  anchor interval, which is exactly how ``bracketing()`` calls it.

Coverage: SCOPE31-PARTIAL -- pins eleven MATLAB-measured cases, the tie-break,
the degenerate-leading-coefficient path and the grumble. Each of the eight
grumble clauses refuses a non-finite argument, as the ``.m``'s
``(~isfinite(x))`` limbs do, and each of the eight is pinned below.

The ``imag(s)~=0`` filter is a faithfulness measure and is deliberately NOT
pinned by an output: a cubic whose derivative has no real root is strictly
monotonic, so the candidates the filter removes could not have won. See
``test_complex_stationary_points_are_discarded``.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.cubic_interp import cubic_interp

# Measured on MATLAB R2025b. Columns: arguments, alpha, fx
# fmt: off
MATLAB_CASES = [
    # (end_a, end_b, alpha_a, alpha_b, f_a, dir_der_a, f_b, dir_der_b)   alpha                   fx
    ((0,    1,   0, 1,  0,  1,   0, -1),   0.5,                  0.25),
    ((0,    2,   0, 1,  0,  1,   0, -1),   0.5,                  0.25),
    ((2,    6,   1, 2, -1,  2,   3,  1),   2.0592129611543726,   3.0301255080531311),
    ((0.1,  0.9, 0, 1,  0, -1,   0,  1),   0.90000000000000002, -0.089999999999999983),
    ((1,    0,   1, 0,  0, -1,   0,  1),   0.5,                  0.25),
    ((0,    1,   0, 1,  0,  1,   1,  1),   1.0,                  1.0),
    ((0,    1,   0, 1,  0,  0,   1,  2),   1.0,                  1.0),
    ((2,    4,   0, 1,  0,  1, 0.5, -0.2), 2.0,                 -0.79999999999999982),
    ((0,    1,   0, 1,  0,  3,   1, -3),   0.70710678118654757,  1.4142135623730949),
    ((-1,   2,   0, 1,  1, -2,   0,  2),   2.0,                  9.0),
    ((0,    1,   1, 0,  0,  1,   0, -1),   1.0,                  0.0),
]
# fmt: on


class TestMatlabParity:
    """Every case below is a MATLAB run, not a hand calculation."""

    @pytest.mark.parametrize(('args', 'alpha_ref', 'fx_ref'), MATLAB_CASES)
    def test_matches_matlab(self, args, alpha_ref, fx_ref):
        alpha, fx = cubic_interp(*args)
        assert alpha == pytest.approx(alpha_ref, rel=0, abs=1e-14)
        assert fx == pytest.approx(fx_ref, rel=0, abs=1e-14)

    def test_upstream_regression_fixture(self):
        # tests/kernel/test_optimcon_support_paths.m asserts exactly this pair:
        # a Hermite cubic with opposite endpoint slopes peaks halfway, at 1/4
        alpha, fx = cubic_interp(0, 1, 0, 1, 0, 1, 0, -1)
        assert alpha == pytest.approx(0.5, abs=1e-14)
        assert fx == pytest.approx(0.25, abs=1e-14)


class TestCandidateOrdering:
    """The tie-break and the bound handling are orderings, not numbers."""

    def test_first_maximum_wins_on_a_tie(self):
        # The normalised model s^2 - s is exactly 0 at BOTH bounds, MATLAB's max() takes
        # the first, min(bounds) = 0, so alpha = alpha_a + 0*(alpha_b-alpha_a) = 1; taking
        # the last maximum, or sorting the candidates the other way, would return 0
        alpha, fx = cubic_interp(0, 1, 1, 0, 0, 1, 0, -1)
        assert alpha == pytest.approx(1.0, abs=1e-14)
        assert fx == pytest.approx(0.0, abs=1e-14)

    def test_reversed_anchors(self):
        # alpha_b < alpha_a. bounds comes out descending and min/max sort it
        alpha, fx = cubic_interp(1, 0, 1, 0, 0, -1, 0, 1)
        assert alpha == pytest.approx(0.5, abs=1e-14)
        assert fx == pytest.approx(0.25, abs=1e-14)

    def test_bounds_outside_the_anchor_interval(self):
        # This is how bracketing() calls it: end_a = 2*alpha_2-alpha_1 and
        # end_b = alpha_2 + tau1*(alpha_2-alpha_1) both lie beyond alpha_b
        alpha, fx = cubic_interp(2, 4, 0, 1, 0, 1, 0.5, -0.2)
        assert alpha == pytest.approx(2.0, abs=1e-14)
        assert fx == pytest.approx(-0.79999999999999982, abs=1e-14)

    def test_interior_root_can_beat_both_bounds(self):
        # The (2,6,1,2,...) case: the maximiser is a root of the derivative
        # strictly inside the bounds, not a boundary
        alpha, fx = cubic_interp(2, 6, 1, 2, -1, 2, 3, 1)
        assert 2.0 < alpha < 6.0
        assert alpha == pytest.approx(2.0592129611543726, abs=1e-14)
        assert fx == pytest.approx(3.0301255080531311, abs=1e-14)


class TestDegenerateModels:
    """Vanishing leading coefficients must not produce NaN."""

    def test_cubic_term_vanishes(self):
        # c1 == 0 exactly, so the derivative polynomial is [0, 2*c2, c3], whose leading zero
        # np.roots() drops; MATLAB R2025b returns a finite alpha = 1 for these arguments, a
        # row of MATLAB_CASES
        alpha, fx = cubic_interp(0, 1, 0, 1, 0, 0, 1, 2)
        assert np.isfinite(alpha) and np.isfinite(fx)
        assert alpha == pytest.approx(1.0, abs=1e-14)

    def test_linear_model_has_no_stationary_point(self):
        # c1 == c2 == 0, so the derivative is the constant c3 and roots() is
        # empty; only the two boundaries remain in the candidate set
        alpha, fx = cubic_interp(0, 1, 0, 1, 0, 1, 1, 1)
        assert alpha == pytest.approx(1.0, abs=1e-14)
        assert fx == pytest.approx(1.0, abs=1e-14)

    def test_complex_stationary_points_are_discarded(self):
        # The derivative 6s^2-6s+2 has a conjugate pair of roots, which the imag()~=0
        # filter removes; the output cannot see the filter (see the module docstring),
        # so what is pinned is that the pair does not reach polyval and turn alpha complex
        assert np.iscomplex(np.roots([6.0, -6.0, 2.0])).all()
        alpha, fx = cubic_interp(0, 1, 0, 1, 0, 2, 1, 2)
        assert not np.iscomplexobj(alpha)
        assert np.isfinite(alpha) and np.isfinite(fx)
        assert alpha == pytest.approx(1.0, abs=1e-14)
        assert fx == pytest.approx(1.0, abs=1e-14)


class TestGrumble:
    """The .m rejects non-scalars, non-finite values and coincident anchors."""

    def test_coincident_anchors_rejected(self):
        with pytest.raises(ValueError, match='alpha_A and alpha_B must be different'):
            cubic_interp(0, 1, 1, 1, 0, 1, 0, -1)

    def test_array_argument_rejected(self):
        with pytest.raises(ValueError, match='end_A must be a finite real scalar'):
            cubic_interp(np.array([0.0, 1.0]), 1, 0, 1, 0, 1, 0, -1)

    def test_complex_argument_rejected(self):
        with pytest.raises(ValueError, match='f_A must be a finite real scalar'):
            cubic_interp(0, 1, 0, 1, 1j, 1, 0, -1)

    def test_none_argument_rejected(self):
        with pytest.raises(ValueError, match='dir_deriv_B must be a finite real scalar'):
            cubic_interp(0, 1, 0, 1, 0, 1, 0, None)

    @pytest.mark.parametrize(
        ('position', 'name'),
        [
            (0, 'end_A'),
            (1, 'end_B'),
            (2, 'alpha_A'),
            (3, 'alpha_B'),
            (4, 'f_A'),
            (5, 'dir_deriv_A'),
            (6, 'f_B'),
            (7, 'dir_deriv_B'),
        ],
    )
    @pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan])
    def test_non_finite_argument_rejected(self, position, name, bad):
        # Unrefused, an Inf or NaN anchor would reach the cubic arithmetic and come
        # back out as a NaN alpha that bracketing adopts as its next trial point
        args = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0]
        args[position] = bad
        with pytest.raises(ValueError, match=f'{name} must be a finite real scalar'):
            cubic_interp(*args)

    def test_non_finite_one_element_array_rejected(self):
        # A 1-by-1 array is a MATLAB scalar, so isfinite() applies to it too
        with pytest.raises(ValueError, match='f_A must be a finite real scalar'):
            cubic_interp(0, 1, 0, 1, np.array([np.nan]), 1, 0, -1)

    def test_one_element_array_accepted(self):
        # MATLAB isscalar() is numel(x)==1, so a 1-by-1 array is a scalar
        alpha, fx = cubic_interp(0, 1, 0, 1, np.array([0.0]), 1, 0, -1)
        assert alpha == pytest.approx(0.5, abs=1e-14)
        assert fx == pytest.approx(0.25, abs=1e-14)
