"""
Tests sparse, tensor, and numerical utility helpers. Syntax:

    test_sparse_tensor_utility_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Kronecker-product application, Blicharski invariants,
spectral densities, SVD truncation helpers, sparse density, and related
numerical utilities against direct definitions.

Translated from test_sparse_tensor_utility_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import blinv, blprod, frob_chop, kronm, kronm_new, spden, svd_shrink
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_sparse_tensor_utility_suite():
    """sparse/tensor utilities must match direct dense algebra on small reference cases."""

    # Kronecker-product application must match explicit kron products
    # DIV: 7da8471c2063955ac0bcfd
    Q = [sps.csc_matrix(np.array([[1.0, 2.0], [3.0, 4.0]])), sps.csc_matrix(np.array([[0.0, 5.0], [6.0, 7.0]]))]
    x = np.arange(1.0, 5.0).reshape(-1, 1)
    K = sps.kron(Q[0], Q[1])
    test_close(
        'kronm vector product',
        kronm(Q, x),
        K @ x,
        1e-14,
        1e-14,
        'kronm applies a Kronecker product without explicitly forming it',
    )
    test_close(
        'kronm_new vector product',
        kronm_new(Q, x),
        K @ x,
        1e-14,
        1e-14,
        'kronm_new applies the same Kronecker product using tensor contractions',
    )

    # Blicharski invariants ignore isotropic trace and follow their definitions
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    Lsq, Dsq = blinv(A)
    Lsq_ref = (A[0, 1] - A[1, 0]) ** 2 + (A[0, 2] - A[2, 0]) ** 2 + (A[1, 2] - A[2, 1]) ** 2
    Dsq_ref = (
        A[0, 0] ** 2
        + A[1, 1] ** 2
        + A[2, 2] ** 2
        - A[0, 0] * A[1, 1]
        - A[0, 0] * A[2, 2]
        - A[1, 1] * A[2, 2]
        + (3 / 4) * ((A[0, 1] + A[1, 0]) ** 2 + (A[0, 2] + A[2, 0]) ** 2 + (A[1, 2] + A[2, 1]) ** 2)
    )
    test_close(
        'blinv first-rank invariant',
        Lsq,
        Lsq_ref,
        1e-14,
        1e-14,
        'first-rank Blicharski invariant is the squared antisymmetric tensor amplitude',
    )
    test_close(
        'blinv second-rank invariant',
        Dsq,
        Dsq_ref,
        1e-14,
        1e-14,
        'second-rank Blicharski invariant is the traceless symmetric tensor amplitude',
    )
    B = np.array([[2.0, -1.0, 0.0], [3.0, 4.0, 1.0], [5.0, 6.0, -2.0]])
    X1, X2 = blprod(A, B)
    Lam, Dam = blinv(A - B)
    Lap, Dap = blinv(A + B)
    test_close(
        'blprod first-rank polarisation',
        X1,
        (Lap - Lam) / 4,
        1e-14,
        1e-14,
        'first-rank tensor product uses the polarisation identity',
    )
    test_close(
        'blprod second-rank polarisation',
        X2,
        (Dap - Dam) / 4,
        1e-14,
        1e-14,
        'second-rank tensor product uses the polarisation identity',
    )

    # Lorentzian spectral density follows its closed definition
    L = 2
    Drot = 1.5e6
    omega = 2.0e5
    tau = 1 / (L * (L + 1) * Drot)
    test_close(
        'spden Lorentzian',
        spden(L, Drot, omega),
        (tau / (2 * L + 1)) / (1 + (tau * omega) ** 2),
        1e-20,
        1e-14,
        'spectral density is the rank-dependent Lorentzian rotational correlation function',
    )

    # Frobenius SVD truncation keeps the smallest rank whose dropped tail is below tolerance
    # DIV: 366a959b7206297b766ebd
    s = np.array([5.0, 1.0, 0.01])
    test_close(
        'frob_chop keep count',
        frob_chop(s, 0.02),
        2,
        0,
        0,
        'with tolerance 0.02, only the 0.01 singular value may be dropped in Frobenius norm',
    )

    # svd_shrink factorisation must reconstruct retained singular content
    # DIV: 86c8347eed2991d5593413
    spin_system: dict = {'sys': {'output': 'hush'}}
    rho = np.diag([4.0, 1.0, 1e-6])
    vec, cov = svd_shrink(spin_system, rho, 1e-4)
    test_close(
        'svd_shrink reconstruction',
        vec @ cov.conj().T,
        np.diag([4.0, 1.0, 0.0]),
        1e-12,
        1e-12,
        'svd_shrink returns vector/covector factors for singular values above threshold',
    )
