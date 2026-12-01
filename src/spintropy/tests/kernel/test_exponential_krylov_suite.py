"""
Tests exponential, Chebyshev, and Krylov numerical utilities. Syntax:

    test_exponential_krylov_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Arnoldi basis identities, Chebyshev coefficients,
exponential drop boundary values, and Van Loan exponential-integral
helpers against small closed-form references.

Translated from test_exponential_krylov_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import arnoldi, cheb_coeff, expdrop, expmint, expmint2
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_exponential_krylov_suite():
    """Krylov bases and exponential-integral helpers must reproduce closed-form matrix identities."""

    # Check the Arnoldi orthogonality and projected recurrence identities
    krylov_mat = np.diag([1.0, 2.0, 4.0])
    krylov_op = lambda x: krylov_mat @ x
    # DIV: 8962a7280de33c6a96835a
    V, H = arnoldi(krylov_op, np.array([1.0, 2.0, 3.0]), 2)
    test_close(
        'arnoldi orthonormal basis',
        V.conj().T @ V,
        np.eye(V.shape[1]),
        1e-13,
        1e-13,
        'Arnoldi columns are orthonormal in the Euclidean inner product',
    )
    test_close(
        'arnoldi Hessenberg recurrence',
        krylov_mat @ V[:, 0:2],
        V @ H,
        1e-13,
        1e-13,
        'A*V(:,1:n) equals V*H for the extended Hessenberg matrix',
    )

    # Check exact Arnoldi breakdown from an eigenvector initial condition
    # GAP: 7eb2c89ce7b9ce9702d074
    break_mat = np.array([[5.0, 0.0], [0.0, 7.0]])
    V_break, H_break = arnoldi(lambda x: break_mat @ x, np.array([1.0, 0.0]), 4)
    test_true(
        'arnoldi exact breakdown dimensions',
        (V_break.shape[1] == 1) and (H_break.shape == (1, 1)),
        'an invariant one-dimensional Krylov subspace is returned without zero padding',
    )
    # DIV: 685a22f5f059b8183cbd40
    test_close(
        'arnoldi exact breakdown value',
        H_break,
        np.array([[5.0]]),
        1e-15,
        1e-15,
        'the projected operator on the invariant subspace is the eigenvalue',
    )

    # Check Chebyshev coefficients for a quadratic polynomial in T0,T1,T2
    cheb_poly = lambda x: 2 - 3 * x + 4 * (2 * x**2 - 1)
    cheb_obs = cheb_coeff(cheb_poly, -1, 1, 8)
    cheb_ref = np.array([2.0, -3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    test_close(
        'cheb_coeff quadratic coefficients',
        cheb_obs,
        cheb_ref,
        1e-13,
        1e-13,
        'a degree-two Chebyshev polynomial has only its first three coefficients',
    )

    # Check the exponential drop against the boundary-value closed form
    fall_obs = expdrop(5, 2, 0.4, 5, 3)
    fall_time = np.linspace(0, 0.4, 5)
    fall_scale = (5 - 2) / (1 - np.exp(-3 * 0.4))
    fall_ref = 5 - fall_scale + fall_scale * np.exp(-3 * fall_time)
    test_close(
        'expdrop boundary-value exponential',
        fall_obs,
        fall_ref,
        1e-14,
        1e-14,
        'the exponential drop satisfies both endpoint values and the requested decay rate',
    )
    test_true(
        'expdrop monotonic fall',
        np.all(np.diff(fall_obs) < 0),
        'a positive drop rate from a larger value to a smaller value is strictly monotonic',
    )

    # Check the single exponential integral against a diagonal closed form
    spin_system = local_spin_system()
    left_mat = np.diag([1.0, 2.0])
    mid_mat = np.array([[1.0, 2.0], [3.0, 4.0]]) / 10
    right_mat = np.diag([1 / 2, -3 / 2])
    int_time = 0.35
    int_obs = expmint(spin_system, left_mat, mid_mat, right_mat, int_time)
    int_ref = local_expmint_ref(left_mat, mid_mat, right_mat, int_time)
    test_close(
        'expmint diagonal closed form',
        int_obs,
        int_ref,
        1e-12,
        1e-12,
        'each diagonal-matrix element integrates to a scalar complex exponential quotient',
    )

    # Check the zero-time shortcut in the exponential integral helper
    int_zero = expmint(spin_system, left_mat, mid_mat, right_mat, 0)
    test_close(
        'expmint zero duration shortcut',
        int_zero,
        np.zeros(mid_mat.shape),
        1e-15,
        1e-15,
        'zero integration time returns the zero matrix',
    )

    # Check the nested exponential integral in the scalar nilpotent case
    # DIV: 4e018923da2c25e9706bf1
    nested_time = 0.25
    nested_obs = expmint2(
        spin_system,
        np.array([[0.0]]),
        np.array([[2.0]]),
        np.array([[0.0]]),
        np.array([[3.0]]),
        np.array([[0.0]]),
        nested_time,
    )
    nested_ref = np.array([[2 * 3 * nested_time**2 / 2]])
    test_close(
        'expmint2 scalar nilpotent integral',
        nested_obs,
        nested_ref,
        1e-14,
        1e-14,
        'with zero generators the nested integral reduces to B*D*T^2/2',
    )


def local_spin_system() -> dict:
    """Minimal spin_system structure for propagator, clean_up, and report."""

    # Quiet output, no feature toggles, and small-matrix propagator settings
    spin_system: dict = {}
    spin_system['sys'] = {}
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['sys']['output'] = 'hush'
    spin_system['tols'] = {}
    spin_system['tols']['small_matrix'] = 1000
    spin_system['tols']['prop_chop'] = 1e-14
    spin_system['tols']['dense_matrix'] = 0.5

    return spin_system


def local_expmint_ref(
    left_mat: np.ndarray,
    mid_mat: np.ndarray,
    right_mat: np.ndarray,
    int_time: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Closed-form integral for diagonal A and C matrices."""

    # Allocate the answer and read the two diagonals
    # DIV: 68cb832574757dd27570f4
    int_ref = np.zeros(mid_mat.shape, dtype=complex)
    left_freq = np.diag(left_mat)
    right_freq = np.diag(right_mat)

    # Integrate each element as a scalar complex exponential quotient
    for row in range(left_freq.size):
        for col in range(right_freq.size):
            omega = right_freq[col] - left_freq[row]
            if abs(omega) < np.sqrt(np.finfo(float).eps):
                int_ref[row, col] = mid_mat[row, col] * int_time
            else:
                int_ref[row, col] = mid_mat[row, col] * (np.exp(1j * omega * int_time) - 1) / (1j * omega)

    return int_ref
