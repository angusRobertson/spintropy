"""Tests for kernel/utilities/jacobianest.py.

Ground truth is MATLAB Spinach's `kernel/utilities/jacobianest.m`. The classes
at the end of this file quote MATLAB R2025b. The figures
below were run under MATLAB R2026a with
only `kernel/utilities` on the path -- `jacobianest` calls nothing outside its
own file:

    [j,e]=jacobianest(@(x) x.^2,[1 2])
        j = [2 -0; -0 4]
        e = [5.6051193854639433e-15 0; 0 1.1210238770927887e-14]

    [j,e]=jacobianest(@(x) [exp(x(1))*x(2); sin(x(2))],[1 2])
        j = [5.4365636569180884 2.7182818284590455; -0 -0.41614683654714074]

    jacobianest(@(x) x.^2, int64([1 2]))
        MATLAB:mixedClasses -- Integers can only be combined with integers of
        the same class, or scalar doubles.

The load-bearing case is an integer `x0`. MATLAB's literal `[1 2]` is double,
and its natural Python spelling `np.array([1, 2])` is int64. Kept as int64 into
the perturbation step, it would meet numpy's setitem, which truncates
`x0_i +- delta` toward zero without a word, so `fun` would be evaluated at
integer points while the difference was still divided by the untruncated
`delta`: `jac[0,0] = 1.92000047` for the derivative of `x**2` at 1. An integer
`x0` differentiates exactly as the double `[1 2]` does in MATLAB.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import jacobianest

# MATLAB R2026a, jacobianest(@(x) x.^2,[1 2])
# fmt: off
MATLAB_SQUARE_JAC = np.array([[2.0, 0.0],
                              [0.0, 4.0]])
MATLAB_SQUARE_ERR = np.array([[5.6051193854639433e-15, 0.0],
                              [0.0, 1.1210238770927887e-14]])

# MATLAB R2026a, jacobianest(@(x) [exp(x(1))*x(2); sin(x(2))],[1 2])
MATLAB_MIXED_JAC = np.array([[5.4365636569180884,  2.7182818284590455],
                             [0.0,                -0.41614683654714074]])
# fmt: on


def square(x):
    """Elementwise square, the Jacobian of which is diag(2*x)."""

    return x**2


def mixed(x):
    """A two-variable function whose Jacobian has a structural zero."""

    return np.array([np.exp(x[0]) * x[1], np.sin(x[1])])


def test_integer_x0_matches_matlab_double_literal():
    """np.array([1, 2]) must differentiate like MATLAB's double [1 2]."""

    x0 = np.array([1, 2])
    assert np.issubdtype(x0.dtype, np.integer)

    jac, err = jacobianest(square, x0)

    np.testing.assert_allclose(jac, MATLAB_SQUARE_JAC, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(err, MATLAB_SQUARE_ERR, rtol=0, atol=1e-13)


def test_integer_x0_matches_matlab_on_a_nonlinear_function():
    """The same promotion must hold where the Romberg pick is not trivial."""

    jac, _ = jacobianest(mixed, np.array([1, 2]))

    np.testing.assert_allclose(jac, MATLAB_MIXED_JAC, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.int8, np.int32, np.int64, np.uint8, np.uint64])
def test_every_integer_dtype_gives_the_float_answer(dtype):
    """Every integer width, signed or not, gives exactly the float64 result.

    Unsigned widths are included because every backward point x0_i - delta(j)
    with delta(j) > x0_i is negative, which no unsigned dtype can hold.
    """

    jac_int, err_int = jacobianest(square, np.array([1, 2], dtype=dtype))
    jac_float, err_float = jacobianest(square, np.array([1.0, 2.0]))

    np.testing.assert_array_equal(jac_int, jac_float)
    np.testing.assert_array_equal(err_int, err_float)


def test_integer_x0_is_not_modified():
    """The caller's array keeps its values and its dtype."""

    x0 = np.array([1, 2])
    jacobianest(square, x0)

    assert x0.dtype == np.array([1, 2]).dtype
    np.testing.assert_array_equal(x0, [1, 2])


def test_fun_sees_the_exact_perturbed_points_for_integer_x0():
    """Every point handed to fun is x0 with one element moved by x0_i*relativedelta.

    In jacobianest.m, delta = x0_i*relativedelta, and fun is called
    at swapelement(x0,i,x0_i +- delta(j)). Record the calls and check the first
    element's 26 forward points against the .m's own step table.
    """

    seen = []

    def recorder(x):
        seen.append(np.array(x, dtype=float, copy=True))
        return x**2

    jacobianest(recorder, np.array([1, 2]))

    relativedelta = 100 * 2.0000001 ** np.arange(0, -26, -1)
    forward = np.array([point[0] for point in seen[1:53:2]])

    np.testing.assert_allclose(forward, 1 + relativedelta, rtol=1e-15, atol=0)
    assert all(point[1] == 2 for point in seen[1:53])


def test_float_x0_matches_matlab():
    """A float64 x0 reproduces MATLAB's Jacobian of the nonlinear function."""

    jac, _ = jacobianest(mixed, np.array([1.0, 2.0]))

    np.testing.assert_allclose(jac, MATLAB_MIXED_JAC, rtol=1e-12, atol=1e-12)


def test_output_shape_is_n_by_p():
    """jac is (numel(fun(x0)), numel(x0)), as the .m's header states."""

    jac, err = jacobianest(lambda x: np.array([x[0] * x[1], x[1], x[2] ** 3, 1.0]), np.array([1.0, 2.0, 3.0]))

    assert jac.shape == (4, 3)
    assert err.shape == (4, 3)
    np.testing.assert_allclose(jac[:, 2], [0.0, 0.0, 27.0, 0.0], rtol=1e-12, atol=1e-12)


def test_empty_output_begets_empty():
    """jacobianest.m's 'empty begets empty': an empty fun(x0) gives zeros(0,nx) for both outputs."""

    jac, err = jacobianest(lambda x: np.array([]), np.array([1.0, 2.0, 3.0]))

    assert jac.shape == (0, 3)
    assert err.shape == (0, 3)


def test_grumble_rejects_a_non_callable():
    """jacobianest.m's grumble: fun must be a function handle."""

    with pytest.raises(ValueError, match='fun must be a callable'):
        jacobianest(np.array([1.0]), np.array([1.0]))


@pytest.mark.parametrize('x0', [np.array([True, False]), np.array(['1', '2'])])
def test_grumble_rejects_non_numeric_x0(x0):
    """jacobianest.m's grumble: x0 must be numeric; MATLAB logicals are not."""

    with pytest.raises(ValueError, match='x0 must be numeric'):
        jacobianest(square, x0)


class TestAnArrayX0KeepsItsShapeAndMatlabsOrder:
    """MATLAB's x0(i) is column-major, and swapelement keeps x0's shape.

    The figures are MATLAB R2025b's, measured by running
    `jacobianest.m` on the same functions and points.
    """

    TWO_BY_TWO = np.array([[1.0, 2.0], [3.0, 4.0]])

    def test_a_shape_sensitive_sum(self):
        """jacobianest(@(x) sum(x,1),[1 2;3 4]) is [1 1 0 0; 0 0 1 1]."""

        jac, _ = jacobianest(lambda x: x.sum(axis=0), self.TWO_BY_TWO)

        np.testing.assert_allclose(jac, [[1, 1, 0, 0], [0, 0, 1, 1]], rtol=0, atol=1e-13)

    def test_elementwise_square(self):
        """jacobianest(@(x) x.^2,[1 2;3 4]) is diag(2,6,4,8), both axes column-major."""

        jac, _ = jacobianest(lambda x: x**2, self.TWO_BY_TWO)

        np.testing.assert_allclose(jac, np.diag([2.0, 6.0, 4.0, 8.0]), rtol=0, atol=1e-12)

    def test_indexing_by_row_and_column(self):
        """jacobianest(@(x) [x(1,2);x(2,1)],[1 2;3 4]) is [0 0 1 0; 0 1 0 0]."""

        jac, _ = jacobianest(lambda x: np.array([x[0, 1], x[1, 0]]), self.TWO_BY_TWO)

        np.testing.assert_allclose(jac, [[0, 0, 1, 0], [0, 1, 0, 0]], rtol=0, atol=1e-13)

    def test_a_column_vector(self):
        """jacobianest(@(x) [x(1,1)^2;x(2,1)^2],[2;0.3]) is diag(4,0.6)."""

        jac, _ = jacobianest(lambda x: np.array([x[0, 0] ** 2, x[1, 0] ** 2]), np.array([[2.0], [0.3]]))

        np.testing.assert_allclose(jac, np.diag([4.0, 0.6]), rtol=0, atol=1e-13)

    def test_a_non_square_array(self):
        """jacobianest(@(x) [x(1,3)*x(2,1);sum(x(:))],[1 2 3;4 5 6])."""

        jac, _ = jacobianest(
            lambda x: np.array([x[0, 2] * x[1, 0], x.sum()]), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        )

        np.testing.assert_allclose(jac, [[0, 3, 0, 0, 4, 0], [1, 1, 1, 1, 1, 1]], rtol=0, atol=1e-12)

    def test_fun_gets_the_shape_of_x0_at_every_point(self):
        shapes = set()

        def recorder(x):
            shapes.add(x.shape)
            return x.sum(axis=0)

        jacobianest(recorder, self.TWO_BY_TWO)

        assert shapes == {(2, 2)}

    def test_the_caller_keeps_its_array(self):
        x0 = self.TWO_BY_TWO.copy()
        jacobianest(lambda x: x**2, x0)

        np.testing.assert_array_equal(x0, self.TWO_BY_TWO)


class TestAComplexFunctionKeepsItsImaginaryPart:
    """MATLAB's arrays turn complex on assignment, and numpy's float64 ones discard.

    MATLAB's `der_romb = rombcoefs(1,:)'` is a conjugate transpose, so the Jacobian of
    a complex function is the conjugate of the derivative. That holds in R2025b, by
    measurement, and jacobianest() follows it.
    """

    def test_a_complex_exponential(self):
        """jacobianest(@(x) exp(1i*x),0.5) is -0.47942553860420534 - 0.87758256189038175i."""

        jac, err = jacobianest(lambda x: np.exp(1j * x), np.array([0.5]))

        np.testing.assert_allclose(jac, [[-0.47942553860420534 - 0.87758256189038175j]], rtol=0, atol=1e-12)
        assert np.abs(err[0, 0]) < 1e-12

    def test_it_is_the_conjugate_of_the_derivative(self):
        """The identity behind the figure above: d/dx exp(ix) = i*exp(ix)."""

        jac, _ = jacobianest(lambda x: np.exp(1j * x), np.array([0.5]))

        np.testing.assert_allclose(jac[0, 0], np.conj(1j * np.exp(0.5j)), rtol=0, atol=1e-12)

    def test_a_real_row_beside_a_complex_one(self):
        """jacobianest(@(x) [exp(1i*x);x.^2],0.5) has a real second row."""

        jac, _ = jacobianest(lambda x: np.concatenate([np.exp(1j * x), x**2]), np.array([0.5]))

        np.testing.assert_allclose(
            jac, [[-0.47942553860420534 - 0.87758256189038175j], [1.0 + 0.0j]], rtol=0, atol=1e-12
        )

    def test_a_complex_x0(self):
        """jacobianest(@(x) x.^2,[1+1i 2]) is [2-2i 0; 0 4]."""

        jac, _ = jacobianest(lambda x: x**2, np.array([1 + 1j, 2]))

        np.testing.assert_allclose(jac, [[2 - 2j, 0], [0, 4]], rtol=0, atol=1e-12)

    def test_a_function_that_turns_complex_only_at_the_wide_steps(self):
        """jacobianest(@(x) sqrt(x),1) is 0.50000000000002309, measured real in MATLAB."""

        jac, _ = jacobianest(np.emath.sqrt, np.array([1.0]))

        np.testing.assert_allclose(jac, [[0.5]], rtol=0, atol=1e-11)

    def test_no_complex_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            jacobianest(lambda x: np.exp(1j * x), np.array([0.5]))


class TestARealFunctionStaysReal:
    """A complex buffer must leave no trace on real input."""

    def test_the_outputs_are_float64(self):
        jac, err = jacobianest(mixed, np.array([1.0, 2.0]))

        assert jac.dtype == np.float64
        assert err.dtype == np.float64

    def test_a_real_part_is_not_altered_by_the_round_trip(self):
        """Pinned on the error estimate, which carries the last digits."""

        _, err = jacobianest(square, np.array([1.0, 2.0]))

        np.testing.assert_allclose(err, MATLAB_SQUARE_ERR, rtol=0, atol=1e-13)


class TestANanEstimateIsNotPicked:
    """MATLAB's min omits NaN, and returns NaN at the first index only when all are."""

    @staticmethod
    def _square_inside_ten(x):
        """x.^2+0./(abs(x)<10), which is NaN at |x|>=10 and so at the four widest steps."""

        return x**2 + np.where(np.abs(x) < 10, 0.0, np.nan)

    def test_nan_at_the_wide_steps(self):
        """MATLAB R2025b: jac=2.0000000000000004, err=0."""

        jac, err = jacobianest(self._square_inside_ten, np.array([1.0]))

        assert jac.dtype == np.float64
        np.testing.assert_allclose(jac, [[2.0000000000000004]], rtol=0, atol=1e-13)
        np.testing.assert_allclose(err, [[0.0]], rtol=0, atol=1e-13)

    def test_nan_everywhere(self):
        """MATLAB R2025b: jac=NaN, err=NaN, and no error."""

        jac, err = jacobianest(lambda x: np.nan * x, np.array([1.0]))

        assert np.isnan(jac[0, 0])
        assert np.isnan(err[0, 0])

    def test_a_logarithm_that_turns_complex_at_the_wide_steps(self):
        """jacobianest(@(x) log(x),[1 2]) is diag(1.0000000000001612,0.50000000000004585)."""

        jac, _ = jacobianest(np.emath.log, np.array([1.0, 2.0]))

        np.testing.assert_allclose(jac, np.diag([1.0, 0.5]), rtol=0, atol=1e-11)


class TestMatlabsComplexOrder:
    """sort and min on a complex array go by magnitude, then by angle."""

    @staticmethod
    def _order(values):
        from spintropy.kernel.utilities.jacobianest import _magnitude_order

        return _magnitude_order(np.array(values)).tolist()

    def test_magnitude_comes_first(self):
        assert self._order([3 + 0j, 1j, 2 + 0j]) == [1, 2, 0]

    def test_ties_go_by_angle(self):
        assert self._order([1j, -1 + 0j, 1 + 0j]) == [2, 0, 1]

    def test_nan_goes_last_and_inf_before_it(self):
        assert self._order([np.nan, np.inf, 1.0]) == [2, 1, 0]

    def test_all_nan_keeps_the_first(self):
        assert self._order([np.nan, np.nan])[0] == 0


class TestIdentitiesThatNeedNoMatlab:
    """Calculus that fixes the order and the conjugation without reading the .m."""

    def test_the_vec_identity_fixes_the_column_major_order(self):
        """vec(X*V) = kron(V.T, I)*vec(X), and vec is column-major by definition."""

        multiplier = np.array([1.0, 2.0, 3.0])
        x0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        jac, _ = jacobianest(lambda x: x @ multiplier, x0)

        np.testing.assert_allclose(jac, np.kron(multiplier, np.eye(2)), rtol=0, atol=1e-12)

    def test_the_vec_identity_with_a_complex_multiplier_is_conjugated(self):
        """The same identity through the conjugate that a complex Jacobian carries."""

        multiplier = np.array([1.0, 2.0j])
        x0 = np.array([[1.0, 2.0], [3.0, 4.0]])

        jac, _ = jacobianest(lambda x: x @ multiplier, x0)

        np.testing.assert_allclose(jac, np.kron(multiplier.conj(), np.eye(2)), rtol=0, atol=1e-12)

    def test_a_complex_function_splits_into_two_real_ones(self):
        """conj(f') = (Re f)' - 1j*(Im f)', where the right-hand side stays on the real path."""

        function = lambda x: np.exp(1j * x) + x**3
        x0 = np.array([0.7])

        jac, _ = jacobianest(function, x0)
        real_jac, _ = jacobianest(lambda x: function(x).real, x0)
        imag_jac, _ = jacobianest(lambda x: function(x).imag, x0)

        np.testing.assert_allclose(jac, real_jac - 1j * imag_jac, rtol=0, atol=1e-11)

    def test_a_holomorphic_function_at_a_complex_point(self):
        """exp at 1+2i is its own derivative, conjugated."""

        jac, _ = jacobianest(np.exp, np.array([1 + 2j]))

        np.testing.assert_allclose(jac, [[np.conj(np.exp(1 + 2j))]], rtol=0, atol=1e-11)

    @pytest.mark.parametrize('cutoff', [10.0, 5.0, 3.0])
    def test_a_function_undefined_at_the_wide_steps_keeps_its_derivative(self, cutoff):
        """Every cutoff leaves at least four NaN steps, and the finite ones still give 3*x**2."""

        jac, _ = jacobianest(lambda x: x**3 + np.where(np.abs(x) < cutoff, 0.0, np.nan), np.array([2.0]))

        np.testing.assert_allclose(jac, [[12.0]], rtol=0, atol=1e-9)
