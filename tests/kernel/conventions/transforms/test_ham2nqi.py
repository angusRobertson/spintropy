"""Tests for kernel/conventions/transforms/ham2nqi.py, a single-spin Hamiltonian back to its Zeeman and NQI parts.

Target: src/spintropy/kernel/conventions/transforms/ham2nqi.py

The reference answers were measured in MATLAB R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import ham2nqi, pauli

# A diagonal direction orthogonal to Sz and to T(2,0) at spin 3/2: a pure rank-3 term of unit weight
SPIN_3_2_CUBIC = np.diag([1.0, -3.0, 3.0, -1.0])

# Sz^2 - (5/4)*unit at spin 3/2
SPIN_3_2_QUADRATIC = np.diag([1.0, -1.0, -1.0, 1.0])


def _hamiltonian(omega, Q):
    """`H = omega(1)*Sx + omega(2)*Sy + omega(3)*Sz + [Sx Sy Sz]*Q*[Sx Sy Sz].'`, the function's own definition."""

    def build(mult):
        spin_operators = pauli(mult)
        vector = [spin_operators[axis].toarray() for axis in 'xyz']
        H = sum(omega[k] * vector[k] for k in range(3))
        return H + sum(Q[k, m] * vector[k] @ vector[m] for k in range(3) for m in range(3))

    return build


class TestTheReconstructionTolerance:
    """`ham2nqi.m` allows a residual of `1e-6*norm(H,2)`, about 4.5e8 times `10*eps`."""

    def test_a_small_cubic_term_is_within_it(self):
        omega, Q = ham2nqi(SPIN_3_2_QUADRATIC + 1e-9 * SPIN_3_2_CUBIC)
        np.testing.assert_allclose(omega, np.zeros(3), rtol=0, atol=1e-15)
        np.testing.assert_allclose(Q, np.diag([-1 / 3, -1 / 3, 2 / 3]), rtol=0, atol=1e-15)

    def test_a_large_cubic_term_is_past_it(self):
        with pytest.raises(ValueError, match='terms of cubic or higher order'):
            ham2nqi(SPIN_3_2_QUADRATIC + 1e-5 * SPIN_3_2_CUBIC)

    def test_the_limit_is_relative_to_the_norm_of_h(self):
        """The same relative admixture passes at a thousand times the scale, which an absolute limit would refuse."""
        H = 1e3 * (SPIN_3_2_QUADRATIC + 1e-9 * SPIN_3_2_CUBIC)
        assert np.linalg.norm(1e3 * 1e-9 * SPIN_3_2_CUBIC, 2) > 1e-6
        omega, Q = ham2nqi(H)
        np.testing.assert_allclose(Q, 1e3 * np.diag([-1 / 3, -1 / 3, 2 / 3]), rtol=1e-14, atol=1e-12)


class TestTheGrumble:
    """The reconstruction is Hermitian, so a Hermiticity check must not lean on its tolerance any more."""

    @staticmethod
    def _anti_hermitian():
        A = np.zeros((4, 4))
        A[0, 1] = 1.0
        A[1, 0] = -1.0
        return A

    def test_an_anti_hermitian_part_under_the_new_limit_is_refused(self):
        """`ishermitian` refuses this in MATLAB, and ham2nqi must refuse it too."""
        with pytest.raises(ValueError, match='traceless, Hermitian'):
            ham2nqi(SPIN_3_2_QUADRATIC + 1e-9 * self._anti_hermitian())

    def test_a_round_off_asymmetry_is_admitted(self):
        """ham2nqi's loosening of `ishermitian`: a residue of a few ulps is not a non-Hermitian operator."""
        omega, Q = ham2nqi(SPIN_3_2_QUADRATIC + 1e-16 * self._anti_hermitian())
        np.testing.assert_allclose(Q, np.diag([-1 / 3, -1 / 3, 2 / 3]), rtol=0, atol=1e-15)

    def test_a_round_off_trace_is_admitted(self):
        """ham2nqi's loosening of the trace clause: five ulps, against MATLAB's one."""
        H = SPIN_3_2_QUADRATIC.copy()
        H[0, 0] = H[0, 0] + 5 * np.finfo(float).eps
        omega, Q = ham2nqi(H)
        np.testing.assert_allclose(Q, np.diag([-1 / 3, -1 / 3, 2 / 3]), rtol=0, atol=1e-14)

    @pytest.mark.parametrize(
        'H',
        [
            pytest.param(np.array([[1.0, 2.0], [0.0, -1.0]]), id='not Hermitian'),
            pytest.param(np.diag([1.0, 1.0]), id='not traceless'),
            pytest.param(np.array([[0.0]]), id='too small'),
            pytest.param(np.array([['a', 'b'], ['c', 'd']]), id='not numeric'),
        ],
    )
    def test_a_bad_hamiltonian_is_refused(self, H):
        with pytest.raises(ValueError, match='traceless, Hermitian'):
            ham2nqi(H)


class TestTheDecomposition:
    """Independent of the projections: a Hamiltonian built from known parts gives those parts back."""

    @pytest.mark.parametrize('mult', [3, 4, 5, 6])
    def test_the_parts_come_back(self, mult):
        omega = np.array([0.3, -0.7, 1.1])
        Q = np.array([[0.5, 0.2, -0.1], [0.2, -0.9, 0.4], [-0.1, 0.4, 0.4]])
        H = _hamiltonian(omega, Q)(mult)
        H = H - np.trace(H) / mult * np.eye(mult)
        omega_out, Q_out = ham2nqi(H)
        np.testing.assert_allclose(omega_out, omega, rtol=0, atol=1e-12)
        np.testing.assert_allclose(Q_out, Q, rtol=0, atol=1e-12)

    def test_spin_one_half_has_no_quadratic_part(self):
        omega = np.array([0.3, -0.7, 1.1])
        H = _hamiltonian(omega, np.zeros((3, 3)))(2)
        omega_out, Q_out = ham2nqi(H)
        np.testing.assert_allclose(omega_out, omega, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(Q_out, np.zeros((3, 3)))

    def test_a_sparse_hamiltonian_gives_the_dense_answer(self):
        omega_dense, Q_dense = ham2nqi(SPIN_3_2_QUADRATIC)
        omega_sparse, Q_sparse = ham2nqi(sps.csc_matrix(SPIN_3_2_QUADRATIC))
        np.testing.assert_array_equal(omega_sparse, omega_dense)
        np.testing.assert_array_equal(Q_sparse, Q_dense)
