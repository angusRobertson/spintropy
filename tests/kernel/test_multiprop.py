"""Tests for kernel/multiprop.py.

The binary squaring itself is checked against explicit matrix powers by the
physics oracle, `test_multiprop_adaptive`. What is pinned here is the
dtype the squaring runs in.

A number written without a point is an int64 in numpy and a double in MATLAB.
Repeated squaring wraps in int64 with no warning. The expected values are MATLAB
R2025b's, measured with `tols.prop_chop=0`:

    multiprop(ss,3,1,64)                     3.4336838202925124e+30
    multiprop(ss,[3 0;0 2],[1;1],64)         [3.4336838202925124e+30; 1.8446744073709552e+19]
    multiprop(ss_hilb,[3 0;0 2],[1 1;1 1],40)

MATLAB given `int32(3)` saturates at intmax instead, and returns 2147483647;
`multiprop()` answers as MATLAB does for the double that the same digits spell.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import multiprop
from spintropy.kernel.multiprop import _as_matrix

MATLAB_3_TO_THE_64 = 3.4336838202925124e30
MATLAB_2_TO_THE_64 = 1.8446744073709552e19

# multiprop(ss_hilb,[3 0;0 2],[1 1;1 1],40), MATLAB R2025b
# fmt: off
MATLAB_HILBERT = np.array([[1.4780882941434593e38, 1.3367494538843734e31],
                           [1.3367494538843734e31, 1.2089258196146292e24]])
# fmt: on


def _spin_system(formalism='zeeman-wavef', prop_chop=0):
    """The fields multiprop and clean_up read."""

    return {
        'sys': {'enable': [], 'disable': []},
        'bas': {'formalism': formalism},
        'tols': {'prop_chop': prop_chop, 'dense_matrix': 0.15, 'small_matrix': 200},
    }


class TestAnIntegerPropagatorIsADouble:
    """The failing calls: every one wraps when squared in int64."""

    def test_a_python_int_scalar(self):
        rho = multiprop(_spin_system(), 3, 1, 64)

        assert rho.dtype == np.float64
        assert rho.item() == pytest.approx(MATLAB_3_TO_THE_64, rel=1e-14)

    def test_a_numpy_integer_scalar(self):
        rho = multiprop(_spin_system(), np.int64(3), np.int64(1), 64)

        assert rho.item() == pytest.approx(MATLAB_3_TO_THE_64, rel=1e-14)

    @pytest.mark.parametrize('dtype', [np.int16, np.int32, np.int64, np.uint64])
    def test_an_integer_array(self, dtype):
        propagator = np.array([[3, 0], [0, 2]], dtype=dtype)
        state = np.array([[1], [1]], dtype=dtype)

        rho = multiprop(_spin_system(), propagator, state, 64)

        np.testing.assert_allclose(rho, [[MATLAB_3_TO_THE_64], [MATLAB_2_TO_THE_64]], rtol=1e-14, atol=0)

    def test_an_integer_sparse_propagator(self):
        propagator = sps.csc_matrix(np.array([[3, 0], [0, 2]]))
        assert np.issubdtype(propagator.dtype, np.integer)

        rho = multiprop(_spin_system(), propagator, np.array([[1.0], [1.0]]), 64)

        np.testing.assert_allclose(rho, [[MATLAB_3_TO_THE_64], [MATLAB_2_TO_THE_64]], rtol=1e-14, atol=0)

    def test_the_two_sided_action(self):
        rho = multiprop(_spin_system('zeeman-hilb'), np.array([[3, 0], [0, 2]]), np.array([[1, 1], [1, 1]]), 40)

        np.testing.assert_allclose(rho, MATLAB_HILBERT, rtol=1e-14, atol=0)

    def test_the_caller_keeps_its_array(self):
        propagator = np.array([[3, 0], [0, 2]])
        multiprop(_spin_system(), propagator, np.array([[1], [1]]), 8)

        assert np.issubdtype(propagator.dtype, np.integer)
        np.testing.assert_array_equal(propagator, [[3, 0], [0, 2]])


class TestFloatAndComplexAreUntouched:
    """Only an integer dtype is converted, so nothing else can move."""

    @pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.complex128])
    def test_a_dense_array_is_the_same_object(self, dtype):
        matrix = np.eye(2, dtype=dtype)
        assert _as_matrix(matrix) is matrix

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_a_sparse_matrix_is_the_same_object(self, dtype):
        matrix = sps.eye(2, format='csc', dtype=dtype)
        assert _as_matrix(matrix) is matrix

    def test_a_float_scalar_is_a_one_by_one_matrix(self):
        """multiprop(spin_system,0.5,2.0,3) is 0.25 in MATLAB R2025b."""

        rho = multiprop(_spin_system(), 0.5, 2.0, 3)

        assert rho.shape == (1, 1) and rho.dtype == np.float64
        assert rho.item() == 0.25

    def test_a_complex_scalar_stays_complex(self):
        rho = multiprop(_spin_system(), 1j, 1.0, 2)

        assert rho.dtype == np.complex128
        assert rho.item() == -1.0

    def test_zero_steps_return_the_callers_state(self):
        state = np.array([[1], [2]])
        assert multiprop(_spin_system(), np.eye(2), state, 0) is state


class TestGrumble:
    """Upstream's clauses, spot-checked."""

    def test_a_logical_propagator_is_refused(self):
        with pytest.raises(ValueError, match='P must be a square matrix.'):
            multiprop(_spin_system(), np.eye(2, dtype=bool), np.ones((2, 1)), 2)

    def test_a_row_vector_state_is_refused(self):
        with pytest.raises(ValueError, match='dimensions of P and rho must be consistent.'):
            multiprop(_spin_system(), np.eye(2), np.array([[1.0, 0.0]]), 2)

    def test_a_fractional_step_count_is_refused(self):
        with pytest.raises(ValueError, match='N must be a non-negative real integer not exceeding flintmax.'):
            multiprop(_spin_system(), np.eye(2), np.ones((2, 1)), 2.5)


class TestAgainstAnExplicitPower:
    """Squaring in double is the matrix power of the double, whatever dtype the digits came in."""

    @pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint16])
    def test_a_power_that_overflows_every_integer_width(self, dtype):
        P = np.array([[2, 1], [1, 3]], dtype=dtype)
        rho = np.array([[1], [0]], dtype=dtype)

        answer = multiprop(_spin_system(), P, rho, 37)

        expected = np.linalg.matrix_power(P.astype(np.float64), 37) @ np.array([[1.0], [0.0]])

        assert answer.dtype == np.float64
        np.testing.assert_allclose(answer, expected, rtol=1e-14, atol=0)
