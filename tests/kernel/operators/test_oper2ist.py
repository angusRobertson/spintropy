"""Parity tests for kernel/operators/oper2ist.py.

Ground truth is MATLAB R2025b: `oper2ist` run on three matrices with the state
list and the real and imaginary part of every coefficient printed to 17
significant figures, plus the reconstruction identity that upstream's own
`tests/kernel/test_operator_expansion_suite.m` and
`examples/fundamentals/operator_tests/commutation_7.m` assert.

The trap this file guards is the OPPOSITE of the usual one. `states` is
already 0-based in the `.m` -- it is `0:(numel(T)-1)`, a Spinach basis index
and not a MATLAB subscript -- so `oper2ist` applies NO shift, and every
upstream consumer spells the conversion out as `T{states(n)+1}`. A body that
"fixed" the index base by subtracting one would put `-1` in the list, and the
reconstruction would silently pick up the LAST tensor by negative indexing
rather than raising. TestIndexBase pins it in both directions.

Coverage: SCOPE31-PARTIAL — pins the coefficients against MATLAB, the index
base, the reconstruction identity, sparse input and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import irr_sph_ten, oper2ist

# A = [1 2 0; 0 -1 3; 4 0 2] through MATLAB R2025b's oper2ist
REAL_3x3 = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [4.0, 0.0, 2.0]])
REAL_3x3_STATES = [0, 1, 2, 5, 6, 8]
REAL_3x3_COEFFS = [
    0.66666666666666663,
    -2.5,
    -0.5,
    0.70710678118654713,
    2.0412414523193148,
    3.9999999999999973,
]

# A = [1+2i 0 3; 0 -1i 0; 2 0 1] through MATLAB R2025b's oper2ist
CPLX_3x3 = np.array([[1 + 2j, 0, 3], [0, -1j, 0], [2, 0, 1]], dtype=complex)
CPLX_3x3_STATES = [0, 2, 4, 6, 8]
CPLX_3x3_COEFFS = [
    0.66666666666666663 + 0.33333333333333331j,
    0.0 + 1.0j,
    2.9999999999999996 + 0.0j,
    0.81649658092772581 + 1.6329931618554516j,
    1.9999999999999987 + 0.0j,
]


def reconstruct(mult, states, coeffs):
    """Sum coeffs[n] * T[states[n]], the identity upstream asserts."""
    t = irr_sph_ten(mult)
    out = np.zeros((mult, mult), dtype=complex)
    for n in range(len(states)):
        out = out + coeffs[n] * t[states[n]].toarray()
    return out


class TestAgainstMatlab:
    """State list and coefficients against the R2025b print-out."""

    def test_real_matrix_states(self):
        states, _ = oper2ist(REAL_3x3)
        assert states.tolist() == REAL_3x3_STATES

    def test_real_matrix_coeffs(self):
        _, coeffs = oper2ist(REAL_3x3)
        assert np.allclose(coeffs, REAL_3x3_COEFFS, rtol=0, atol=1e-13)

    def test_complex_matrix_states(self):
        states, _ = oper2ist(CPLX_3x3)
        assert states.tolist() == CPLX_3x3_STATES

    def test_complex_matrix_coeffs(self):
        _, coeffs = oper2ist(CPLX_3x3)
        assert np.allclose(coeffs, CPLX_3x3_COEFFS, rtol=0, atol=1e-13)


class TestIndexBase:
    """`states` is a 0-based Spinach basis index, not a MATLAB subscript."""

    def test_identity_expands_onto_state_zero(self):
        # T(0,0) is the unit operator and its Spinach index is 0. A body that
        # rebased to 1-based would report 1 here, which is T(1,+1).
        states, coeffs = oper2ist(np.eye(3))
        assert states.tolist() == [0]
        assert coeffs[0] == pytest.approx(1.0)

    def test_states_index_the_tensor_list_with_no_offset(self):
        # The consumer convention is T[states[n]] in Python and
        # T{states(n)+1} in MATLAB. If either side were off by one the
        # reconstruction below would not close.
        states, coeffs = oper2ist(REAL_3x3)
        assert np.allclose(reconstruct(3, states, coeffs), REAL_3x3, rtol=0, atol=1e-12)

    def test_a_one_based_state_list_overruns_the_basis(self):
        # Guards the test above against passing for the wrong reason. This
        # matrix expands onto the top tensor, state 8 of 9, so a rebased list
        # would ask for T[9] and there is no T[9].
        states, coeffs = oper2ist(REAL_3x3)
        assert states.max() == 8
        with pytest.raises(IndexError):
            reconstruct(3, states + 1, coeffs)

    def test_a_one_based_state_list_that_stays_in_range_is_still_wrong(self):
        # And where the shift does NOT overrun, it silently picks the wrong
        # tensor: the identity's expansion becomes T(1,+1).
        states, coeffs = oper2ist(np.eye(3))
        assert not np.allclose(reconstruct(3, states + 1, coeffs), np.eye(3), rtol=0, atol=1e-6)

    def test_no_state_exceeds_the_basis(self):
        states, _ = oper2ist(np.arange(16).reshape(4, 4).astype(float))
        assert states.min() >= 0
        assert states.max() < 16


class TestReconstruction:
    """The identity upstream's own regression suite asserts."""

    @pytest.mark.parametrize('mult', [2, 3, 4, 5])
    def test_round_trip(self, mult):
        rng = np.random.default_rng(20260803 + mult)
        a = rng.standard_normal((mult, mult)) + 1j * rng.standard_normal((mult, mult))
        states, coeffs = oper2ist(a)
        assert np.allclose(reconstruct(mult, states, coeffs), a, rtol=0, atol=1e-11)

    def test_a_single_tensor_expands_onto_itself(self):
        t = irr_sph_ten(4)
        states, coeffs = oper2ist(t[7].toarray())
        assert states.tolist() == [7]
        assert coeffs[0] == pytest.approx(1.0)


class TestInputForms:
    """Sparse input is the normal case, because bos2ist passes one."""

    def test_sparse_input_matches_dense(self):
        dense_states, dense_coeffs = oper2ist(REAL_3x3)
        sparse_states, sparse_coeffs = oper2ist(sps.csc_matrix(REAL_3x3))
        assert sparse_states.tolist() == dense_states.tolist()
        assert np.allclose(sparse_coeffs, dense_coeffs, rtol=0, atol=1e-14)

    def test_the_zero_matrix_expands_onto_nothing(self):
        states, coeffs = oper2ist(np.zeros((3, 3)))
        assert states.size == 0
        assert coeffs.size == 0


class TestGrumble:
    """Rejections, matching oper2ist.m's grumble."""

    def test_non_square_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.zeros((2, 3)))

    def test_one_dimensional_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.zeros(4))

    def test_three_dimensional_rejected(self):
        # ismatrix is false for a 3-D array: R2025b answers
        # 'A must be a square matrix.' to oper2ist(ones(2,2,2)).
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.zeros((2, 2, 2)))

    @pytest.mark.parametrize('bad', ['matrix', None, [[1, 0], [0, 1]]])
    def test_non_array_rejected(self, bad):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(bad)


class TestIsNumericIsATypeTest:
    """islogical is not isnumeric, and a cell array is not numeric either."""

    def test_logical_matrix_rejected(self):
        # R2025b: oper2ist(logical(eye(2))) errors with 'A must be a square
        # matrix.' -- islogical is NOT isnumeric. Without the type test,
        # oper2ist would return states [0], coeffs [1] and no error at all.
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.eye(2, dtype=bool))

    def test_object_dtype_matrix_rejected(self):
        # The nearest thing numpy has to a MATLAB cell array, and R2025b
        # rejects {1 2; 3 4} for the same reason.
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.array([[1, 2], [3, 4]], dtype=object))

    def test_string_dtype_matrix_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(np.array([['a', 'b'], ['c', 'd']]))


class TestBareNumberIsAOneByOneMatrix:
    """isscalar is numel(x)==1 and MATLAB has no zero-dimensional array."""

    @pytest.mark.parametrize('scalar', [5, 5.0, np.float64(5.0), np.array(5.0), np.array([[5.0]]), 5 + 0j])
    def test_scalar_expands_onto_state_zero(self, scalar):
        # R2025b: oper2ist(5) returns states = 0, coeffs = 5. The coerced value has
        # to reach the BODY, which reads a.shape[0] to size the tensor basis and
        # hands `a` to hdot, neither of which accepts a bare number
        states, coeffs = oper2ist(scalar)
        assert states.tolist() == [0]
        assert coeffs[0] == pytest.approx(5.0)

    def test_boolean_scalar_is_still_rejected(self):
        # A Python bool is an int subclass, but its dtype is not numeric and
        # MATLAB's islogical is not isnumeric either.
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2ist(True)
