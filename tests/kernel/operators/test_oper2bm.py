"""Parity tests for kernel/operators/oper2bm.py.

Ground truth is MATLAB R2025b: `oper2bm` run on a 3x3 real matrix, a 3x3
complex matrix and a deterministic 5x5 complex matrix, with the state list and
every coefficient printed to 17 significant figures.

Three things are being pinned that would otherwise be invisible.

  * The SOLVER DISPATCH. MATLAB's `S\\b` inspects the matrix and takes the
    Cholesky branch for the 25x25 Hermitian positive-definite Gram matrix of
    the 5x5 case; `np.linalg.solve` is always LU. Measured on that case, LU
    is a factor of fifteen further from MATLAB and DROPS a state that MATLAB
    keeps. TestSolverDispatch pins the state count that separates them.
  * The CUT. A coefficient is kept when its magnitude is strictly above
    10*eps, an absolute threshold. TestTheCut pins that at one level, where
    the coefficient is exact.
  * The INDEX BASE. `states` is 0-based on both sides, as in `oper2ist`.

What is deliberately NOT pinned is the exact state list at nlevels >= 5 for
matrices with zero-valued coefficients: upstream's absolute `10*eps` cut sits
fifty times below the noise floor of the solve by then.

Coverage: SCOPE31-PARTIAL — pins the coefficients against MATLAB, the solver
dispatch, the cut, the index base, the reconstruction identity and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import boson_mono, oper2bm

# A = [1 2 0; 0 -1 3; 4 0 2] through MATLAB R2025b's oper2bm
REAL_3x3 = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [4.0, 0.0, 2.0]])
REAL_3x3_STATES = [0, 2, 3, 4, 7, 8]
REAL_3x3_COEFFS = [
    0.99999999999999956,
    2.0000000000000004,
    2.8284271247461898,
    -2.0000000000000004,
    0.12132034355964148,
    2.5000000000000004,
]

# A = [1+2i 0 3; 0 -1i 0; 2 0 1] through MATLAB R2025b's oper2bm
CPLX_3x3 = np.array([[1 + 2j, 0, 3], [0, -1j, 0], [2, 0, 1]], dtype=complex)
CPLX_3x3_STATES = [0, 3, 4, 5, 8]
CPLX_3x3_COEFFS = [
    1.0000000000000002 + 1.9999999999999998j,
    1.4142135623730949 + 0.0j,
    -1.0000000000000004 - 3.0000000000000004j,
    2.1213203435596424 + 0.0j,
    1.0000000000000004 + 2.0000000000000009j,
]

# MATLAB's magic(5), used to make a deterministic 5x5 complex test matrix
# fmt: off
MAGIC_5 = np.array([[17.0, 24.0,  1.0,  8.0, 15.0],
                    [23.0,  5.0,  7.0, 14.0, 16.0],
                    [ 4.0,  6.0, 13.0, 20.0, 22.0],
                    [10.0, 12.0, 19.0, 21.0,  3.0],
                    [11.0, 18.0, 25.0,  2.0,  9.0]])
# fmt: on

# reshape(1:25,5,5) is COLUMN-major in MATLAB
DETERMINISTIC_5x5 = np.arange(1, 26).reshape(5, 5, order='F') + 1j * MAGIC_5


def reconstruct(nlevels, states, coeffs):
    """Sum coeffs[n] * B[states[n]], the identity upstream asserts."""
    b = boson_mono(nlevels)
    out = np.zeros((nlevels, nlevels), dtype=complex)
    for n in range(len(states)):
        out = out + coeffs[n] * b[states[n]].toarray()
    return out


class TestAgainstMatlab:
    """State list and coefficients against the R2025b print-out."""

    def test_real_matrix_states(self):
        states, _ = oper2bm(REAL_3x3)
        assert states.tolist() == REAL_3x3_STATES

    def test_real_matrix_coeffs(self):
        _, coeffs = oper2bm(REAL_3x3)
        assert np.allclose(coeffs, REAL_3x3_COEFFS, rtol=0, atol=1e-12)

    def test_complex_matrix_states(self):
        states, _ = oper2bm(CPLX_3x3)
        assert states.tolist() == CPLX_3x3_STATES

    def test_complex_matrix_coeffs(self):
        _, coeffs = oper2bm(CPLX_3x3)
        assert np.allclose(coeffs, CPLX_3x3_COEFFS, rtol=0, atol=1e-12)


class TestSolverDispatch:
    """MATLAB's backslash is a dispatch; np.linalg.solve is always LU."""

    def test_the_five_level_case_keeps_every_state(self):
        # MATLAB keeps all 25. Under np.linalg.solve oper2bm would keep 24 --
        # the c^4 a^4 coefficient comes out as exactly 0.0 rather than the
        # 1.114e-13 of round-off MATLAB's Cholesky branch produces.
        states, _ = oper2bm(DETERMINISTIC_5x5)
        assert states.tolist() == list(range(25))

    def test_the_gram_matrix_is_exactly_hermitian(self):
        # This is what lets MATLAB choose Cholesky, and what scipy.linalg.solve's structure
        # detection checks before it takes a Hermitian solver
        from spintropy import hdot

        b = boson_mono(4)
        dim = len(b)
        overlap = np.array([[hdot(b[n], b[k]) for k in range(dim)] for n in range(dim)], dtype=complex)
        assert np.array_equal(overlap, overlap.conj().T)


class TestIndexBase:
    """`states` is a 0-based Spinach basis index, not a MATLAB subscript."""

    def test_identity_expands_onto_state_zero(self):
        # B(0,0) is the unit operator and its serpentine index is 0.
        states, coeffs = oper2bm(np.eye(3))
        assert states.tolist() == [0]
        assert coeffs[0] == pytest.approx(1.0)

    def test_states_index_the_monomial_list_with_no_offset(self):
        states, coeffs = oper2bm(REAL_3x3)
        assert np.allclose(reconstruct(3, states, coeffs), REAL_3x3, rtol=0, atol=1e-11)

    def test_a_one_based_state_list_overruns_the_basis(self):
        # This matrix expands onto the top monomial, state 8 of 9, so a
        # rebased list would ask for B[9] and there is no B[9].
        states, coeffs = oper2bm(REAL_3x3)
        assert states.max() == 8
        with pytest.raises(IndexError):
            reconstruct(3, states + 1, coeffs)

    def test_a_one_based_state_list_that_stays_in_range_is_still_wrong(self):
        # And where the shift does NOT overrun, it silently picks the wrong
        # monomial: the identity's expansion becomes the creation operator.
        states, coeffs = oper2bm(np.eye(3))
        assert not np.allclose(reconstruct(3, states + 1, coeffs), np.eye(3), rtol=0, atol=1e-6)


class TestReconstruction:
    """The identity upstream's own regression suite asserts."""

    @pytest.mark.parametrize('nlevels', [2, 3, 4])
    def test_round_trip(self, nlevels):
        rng = np.random.default_rng(20260803 + nlevels)
        a = rng.standard_normal((nlevels, nlevels)) + 1j * rng.standard_normal((nlevels, nlevels))
        states, coeffs = oper2bm(a)
        rebuilt = reconstruct(nlevels, states, coeffs)
        assert np.linalg.norm(rebuilt - a) / np.linalg.norm(a) < 1e-8

    def test_five_level_round_trip(self):
        states, coeffs = oper2bm(DETERMINISTIC_5x5)
        rebuilt = reconstruct(5, states, coeffs)
        assert np.linalg.norm(rebuilt - DETERMINISTIC_5x5) / np.linalg.norm(DETERMINISTIC_5x5) < 1e-8

    def test_a_single_monomial_expands_onto_itself(self):
        b = boson_mono(4)
        states, coeffs = oper2bm(b[6].toarray())
        assert states.tolist() == [6]
        assert coeffs[0] == pytest.approx(1.0, abs=1e-12)


class TestInputForms:
    """Sparse input, and the empty expansion."""

    def test_sparse_input_matches_dense(self):
        dense_states, dense_coeffs = oper2bm(REAL_3x3)
        sparse_states, sparse_coeffs = oper2bm(sps.csc_matrix(REAL_3x3))
        assert sparse_states.tolist() == dense_states.tolist()
        assert np.allclose(sparse_coeffs, dense_coeffs, rtol=0, atol=1e-12)

    def test_the_zero_matrix_expands_onto_nothing(self):
        states, coeffs = oper2bm(np.zeros((3, 3)))
        assert states.size == 0
        assert coeffs.size == 0


class TestTheCut:
    """`idx=(abs(coeffs)>10*eps('double'))`: absolute, strict, and nothing else.

    At one level the Gram matrix is [[1]] and the only coefficient is the matrix
    element itself, exactly, so the cut is read off with no round-off from the
    solve. A negative and an imaginary element pin that the cut is on the
    magnitude, not on the signed value or on the real part. Nothing else pins the
    threshold: the five-level state lists in test_enlev2bm.py are compared on the
    states that carry their expansion, and TestSolverDispatch, which needs a
    round-off coefficient of about 1e-13 kept, notices only a cut above that.
    """

    @pytest.mark.parametrize(
        'value, kept',
        [
            (1e-15, False),
            (3e-15, True),
            (10 * np.finfo(float).eps, False),
            (np.nextafter(10 * np.finfo(float).eps, 1.0), True),
            (-1e-15, False),
            (-3e-15, True),
            (3e-15j, True),
        ],
        ids=['below', 'above', 'at', 'one-ulp-above', 'negative-below', 'negative-above', 'imaginary-above'],
    )
    def test_a_one_level_coefficient_is_kept_exactly_when_it_clears_the_cut(self, value, kept):
        states, coeffs = oper2bm(np.array([[value]]))
        assert states.tolist() == ([0] if kept else [])
        assert coeffs.tolist() == ([value] if kept else [])


class TestGrumble:
    """Rejections, matching oper2bm.m's grumble."""

    def test_non_square_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.zeros((2, 3)))

    def test_one_dimensional_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.zeros(4))

    def test_three_dimensional_rejected(self):
        # ismatrix is false for a 3-D array: R2025b answers
        # 'A must be a square matrix.' to oper2bm(ones(2,2,2)).
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.zeros((2, 2, 2)))

    @pytest.mark.parametrize('bad', ['matrix', None, [[1, 0], [0, 1]]])
    def test_non_array_rejected(self, bad):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(bad)


class TestIsNumericIsATypeTest:
    """islogical is not isnumeric, and a cell array is not numeric either.

    The grumble is copied verbatim from oper2ist.py, so both halves of it are
    tested in both places rather than in one.
    """

    def test_logical_matrix_rejected(self):
        # R2025b: oper2bm(logical(eye(2))) errors with 'A must be a square
        # matrix.'. Without the type test, oper2bm would return states [0],
        # coeffs [1] and no error at all.
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.eye(2, dtype=bool))

    def test_object_dtype_matrix_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.array([[1, 2], [3, 4]], dtype=object))

    def test_string_dtype_matrix_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(np.array([['a', 'b'], ['c', 'd']]))


class TestBareNumberIsAOneByOneMatrix:
    """isscalar is numel(x)==1 and MATLAB has no zero-dimensional array."""

    @pytest.mark.parametrize('scalar', [5, 5.0, np.float64(5.0), np.array(5.0), np.array([[5.0]]), 5 + 0j])
    def test_scalar_expands_onto_state_zero(self, scalar):
        # R2025b: oper2bm(5) returns states = 0, coeffs = 5. The coerced value
        # has to reach the BODY, which reads a.shape[0] twice and hands `a`
        # to hdot, none of which accepts a bare number.
        states, coeffs = oper2bm(scalar)
        assert states.tolist() == [0]
        assert coeffs[0] == pytest.approx(5.0)

    def test_boolean_scalar_is_still_rejected(self):
        with pytest.raises(ValueError, match='a must be a square matrix'):
            oper2bm(True)
