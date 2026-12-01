"""Tests for kernel/overloads/ttclass/clearcoeff.py.

The represented matrix must not change when the coefficient moves into the
cores. MATLAB's `^` returns the principal complex root of a negative real base.
numpy returns NaN on a real base, so a float64 power of a negative coefficient
would turn every core into NaN and the train into an all-NaN matrix. MATLAB
R2025b, on a train of `[1;0]` cores:

    (-2)^(1/2)  =  0 + 1.4142135623730951i
    (-8)^(1/3)  =  1 + 1.732050807568877i

    full(clearcoeff(ttclass(-2,{[1;0];[1;0]},0)))        [-2.0000000000000004; 0; 0; 0], real
    full(clearcoeff(ttclass(-8,{[1;0];[1;0];[1;0]},0)))  first element -7.9999999999999964 + 2.2e-15i
    full(clearcoeff(ttclass(-2,{[1;0]},0)))              [-2; 0], real
    full(clearcoeff(ttclass(4,{[1;0];[1;0]},0)))         [4; 0; 0; 0], real

The roots differ from numpy's complex power by rounding, so the agreement with
MATLAB is to rounding and not to the bit.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.clearcoeff import clearcoeff
from spintropy.kernel.overloads.ttclass.full import full

CORE_A = np.array([[1.0], [0.0]])
CORE_B = np.array([[0.5], [2.0]])


class TestANegativeRealCoefficient:
    """The failing input and its relatives."""

    @pytest.mark.parametrize('ncores, coeff', [(2, -2.0), (3, -8.0), (4, -5.0), (5, -0.25)])
    def test_the_represented_matrix_does_not_change(self, ncores, coeff):
        tt = TtClass(coeff, [[CORE_B] for _ in range(ncores)], 0.0)
        cleared = clearcoeff(tt)

        assert not np.any(np.isnan(full(cleared)))
        np.testing.assert_allclose(full(cleared), full(tt), rtol=1e-14, atol=1e-14)

    def test_two_cores_match_matlab(self):
        cleared = clearcoeff(TtClass(-2.0, [[CORE_A], [CORE_A]], 0.0))

        np.testing.assert_allclose(full(cleared).ravel(), [-2.0000000000000004, 0, 0, 0], rtol=0, atol=1e-14)

    def test_three_cores_match_matlab(self):
        cleared = clearcoeff(TtClass(-8.0, [[CORE_A], [CORE_A], [CORE_A]], 0.0))

        np.testing.assert_allclose(full(cleared).ravel()[0], -7.9999999999999964 + 2.2204460492503131e-15j, atol=1e-13)

    def test_the_root_is_principal(self):
        """Every core carries the same root, which is the one in the upper half plane."""

        cleared = clearcoeff(TtClass(-2.0, [[CORE_A], [CORE_A]], 0.0))

        for core_list in cleared.cores:
            scale = core_list[0].ravel()[0]
            assert scale == pytest.approx(1.4142135623730951j, abs=1e-15)

    def test_the_coefficient_becomes_one(self):
        cleared = clearcoeff(TtClass(-2.0, [[CORE_A], [CORE_A]], 0.0))

        np.testing.assert_array_equal(cleared.coeff, [1.0])

    def test_a_shrunk_style_train_with_several_trains(self):
        """One negative and one positive coefficient, summed by full()."""

        tt = TtClass(np.array([-2.0, 3.0]), [[CORE_A, CORE_B], [CORE_B, CORE_A]], np.array([0.0, 0.0]))

        np.testing.assert_allclose(full(clearcoeff(tt)), full(tt), rtol=1e-14, atol=1e-14)

    def test_the_operand_is_not_modified(self):
        tt = TtClass(-2.0, [[CORE_A], [CORE_A]], 0.0)
        clearcoeff(tt)

        assert tt.coeff[0] == -2.0
        assert np.isrealobj(tt.cores[0][0])


class TestWhatStaysReal:
    """MATLAB's root is real wherever the coefficient and the exponent allow it, and so are clearcoeff's cores."""

    def test_a_positive_coefficient(self):
        cleared = clearcoeff(TtClass(4.0, [[CORE_A], [CORE_A]], 0.0))

        assert np.isrealobj(cleared.cores[0][0]) and np.isrealobj(cleared.cores[1][0])
        np.testing.assert_array_equal(full(cleared).ravel(), [4.0, 0.0, 0.0, 0.0])

    def test_a_negative_coefficient_on_one_core(self):
        """The exponent is 1, an integer, so MATLAB's answer is the real -2."""

        cleared = clearcoeff(TtClass(-2.0, [[CORE_A]], 0.0))

        assert np.isrealobj(cleared.cores[0][0])
        np.testing.assert_array_equal(full(cleared).ravel(), [-2.0, 0.0])


class TestAComplexCoefficientIsUntouched:
    """A complex-dtype coefficient never needed the promotion."""

    def test_it_takes_numpys_complex_power(self):
        coeff = np.complex128(-2.0 + 0.0j)
        cleared = clearcoeff(TtClass(np.array([coeff]), [[CORE_A], [CORE_A]], 0.0))

        for core_list in cleared.cores:
            assert core_list[0].ravel()[0] == coeff**0.5


class TestTheRootItself:
    """Each core carries a root whose power is the coefficient, with the principal angle."""

    @pytest.mark.parametrize('ncores, coeff', [(2, -9.0), (3, -27.0), (4, -16.0), (5, -32.0)])
    def test_the_product_of_the_scales_is_the_coefficient(self, ncores, coeff):
        cleared = clearcoeff(TtClass(coeff, [[CORE_A] for _ in range(ncores)], 0.0))

        scales = [core_list[0].ravel()[0] for core_list in cleared.cores]

        assert np.prod(scales) == pytest.approx(coeff, abs=1e-13)
        for scale in scales:
            assert np.angle(scale) == pytest.approx(np.pi / ncores, abs=1e-14)
            assert np.abs(scale) == pytest.approx(np.abs(coeff) ** (1 / ncores), rel=1e-14)

    def test_the_represented_matrix_is_the_kronecker_product(self):
        """Equal cores leave the order of the product out of it."""

        cleared = clearcoeff(TtClass(-3.0, [[CORE_B], [CORE_B], [CORE_B]], 0.0))

        expected = -3.0 * np.kron(np.kron(CORE_B, CORE_B), CORE_B).ravel()

        np.testing.assert_allclose(full(cleared).ravel(), expected, rtol=0, atol=1e-14)
