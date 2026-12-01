"""Tests for kernel/optimcon/hessreg.py.

The expected values are MATLAB R2025b's, measured by running
`hessreg.m` with reg_alpha=1, reg_phi=0.5, reg_max_iter=2500 and
reg_max_cond=eps^(-1/3)/(2*pi):

    [H,data]=hessreg(ss,[1 0;0 -1],[0.5;0.5],data)
        H = [2.2247448713915885 0; 0 0.22474487139158827], data.count.rfo = 1

The load-bearing case is an integer `H`, the natural Python spelling of that
double literal. An augmented Hessian of `H`'s dtype would hold `alpha*g` in an
int64 array, truncated to zero, and the eigenvalue shift of the first iteration
would be computed without the gradient. MATLAB refuses its own integer classes
(`issymmetric` rejects `int32`); `hessreg` answers as MATLAB does for the double
that the same digits spell.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import hessreg

# hessreg(ss,[1 0;0 -1],[0.5;0.5],data), MATLAB R2025b
# fmt: off
MATLAB_H = np.array([[2.2247448713915885, 0.0],
                     [0.0, 0.22474487139158827]])
# fmt: on


def _spin_system(reg_max_iter=2500, reg_max_cond=np.finfo(float).eps ** (-1 / 3) / (2 * np.pi), reg_phi=0.5):
    """The control fields hessreg reads."""

    return {
        'control': {
            'reg_alpha': 1,
            'reg_phi': reg_phi,
            'reg_max_iter': reg_max_iter,
            'reg_max_cond': reg_max_cond,
        }
    }


def _fresh_data():
    """The diagnostic structure with its counter at zero."""

    return {'count': {'rfo': 0}}


class TestAgainstMatlab:
    """The regularised Hessian on the failing input, as a double and as integers."""

    def test_a_float_hessian_matches_matlab(self):
        H, data = hessreg(_spin_system(), np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([0.5, 0.5]), _fresh_data())

        np.testing.assert_allclose(H, MATLAB_H, rtol=1e-14, atol=1e-14)
        assert data['count']['rfo'] == 1

    @pytest.mark.parametrize('dtype', [np.int8, np.int32, np.int64])
    def test_an_integer_hessian_gives_the_same_answer(self, dtype):
        H, data = hessreg(_spin_system(), np.array([[1, 0], [0, -1]], dtype=dtype), np.array([0.5, 0.5]), _fresh_data())

        np.testing.assert_allclose(H, MATLAB_H, rtol=1e-14, atol=1e-14)
        assert H.dtype == np.float64
        assert data['count']['rfo'] == 1

    def test_an_integer_gradient_gives_the_same_answer(self):
        H_int, _ = hessreg(_spin_system(), np.array([[1, 0], [0, -1]]), np.array([1, 2]), _fresh_data())
        H_float, _ = hessreg(_spin_system(), np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, 2.0]), _fresh_data())

        np.testing.assert_array_equal(H_int, H_float)

    def test_the_callers_integer_hessian_is_not_modified(self):
        H = np.array([[1, 0], [0, -1]])
        hessreg(_spin_system(), H, np.array([0.5, 0.5]), _fresh_data())

        assert np.issubdtype(H.dtype, np.integer)
        np.testing.assert_array_equal(H, [[1, 0], [0, -1]])


class TestTheEarlyReturn:
    """A well-conditioned positive definite Hessian comes back untouched."""

    def test_a_float_hessian_is_the_same_object(self):
        H = np.array([[2.0, 0.0], [0.0, 3.0]])
        H_out, data = hessreg(_spin_system(), H, np.array([0.5, 0.5]), _fresh_data())

        assert H_out is H
        assert data['count']['rfo'] == 0

    def test_an_integer_hessian_keeps_its_values(self):
        H_out, data = hessreg(_spin_system(), np.array([[2, 0], [0, 3]]), np.array([0.5, 0.5]), _fresh_data())

        np.testing.assert_array_equal(H_out, [[2.0, 0.0], [0.0, 3.0]])
        assert data['count']['rfo'] == 0


class TestTheWarning:
    """The warning sits on the loop path, and only fires when the target is missed."""

    def test_an_exhausted_loop_warns(self):
        spin_system = _spin_system(reg_max_iter=1, reg_max_cond=1.0, reg_phi=0.9)

        with pytest.warns(UserWarning, match='RFO regularisation failed to reach the target condition number.'):
            hessreg(spin_system, np.diag([1.0, -1e-14]), np.array([1.0, 1.0]), _fresh_data())

    def test_a_converged_loop_does_not_warn(self):
        spin_system = _spin_system(reg_max_iter=200, reg_max_cond=1e4, reg_phi=0.9)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            hessreg(spin_system, np.diag([1.0, -1e-14]), np.array([1.0, 1.0]), _fresh_data())


class TestGrumble:
    """Upstream's clauses, spot-checked."""

    def test_a_complex_hessian_is_refused(self):
        with pytest.raises(ValueError, match='H must be a real square symmetric matrix.'):
            hessreg(_spin_system(), np.eye(2) * 1j, np.array([0.5, 0.5]), _fresh_data())

    def test_an_asymmetric_hessian_is_refused(self):
        with pytest.raises(ValueError, match='H must be a real square symmetric matrix.'):
            hessreg(_spin_system(), np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0.5, 0.5]), _fresh_data())

    def test_a_gradient_of_the_wrong_length_is_refused(self):
        with pytest.raises(ValueError, match='dimensions of g and H must match.'):
            hessreg(_spin_system(), np.eye(2), np.array([0.5, 0.5, 0.5]), _fresh_data())


class TestTheShiftInClosedForm:
    """The augmented matrix of the failing input has the characteristic polynomial -x**3 + 1.5*x."""

    @pytest.mark.parametrize('dtype', [np.int8, np.int64, np.float64])
    def test_the_shift_is_the_square_root_of_three_halves(self, dtype):
        """The eigenvalues are 0 and +-sqrt(3/2), so H gains sqrt(3/2) on its diagonal."""

        H, _ = hessreg(_spin_system(), np.array([[1, 0], [0, -1]], dtype=dtype), np.array([0.5, 0.5]), _fresh_data())

        shift = np.sqrt(1.5)

        np.testing.assert_allclose(H, np.diag([1.0 + shift, -1.0 + shift]), rtol=0, atol=1e-14)
