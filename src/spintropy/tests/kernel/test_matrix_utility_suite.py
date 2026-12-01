"""
Tests small matrix utility functions. Syntax:

    test_matrix_utility_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks low-level matrix helpers that Spinach uses throughout the
kernel for algebra, sparsity, block assembly, and indexing operations.

Translated from test_matrix_utility_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    Polyadic,
    acomm,
    cheap_norm,
    clean_up,
    iseye,
    istraceless,
    krondelta,
    repcols,
    reprows,
    sp_block_diag,
)
from spintropy.kernel.overloads.polyadic.isreal import isreal as poly_isreal
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_matrix_utility_suite():
    """matrix helpers must preserve their exact algebraic definitions."""

    # Define small test matrices
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 1.0], [-1.0, 2.0]])

    # Check anticommutator and cheap norm
    test_close('acomm', acomm(A, B), A @ B + B @ A, 1e-15, 1e-15, 'the anticommutator is AB+BA')
    test_close(
        'cheap_norm CPU',
        cheap_norm(A),
        np.linalg.norm(A, 1),
        1e-15,
        1e-15,
        'for CPU matrices cheap_norm returns the matrix one-norm',
    )

    # Check polyadic norm estimation paths
    P = Polyadic([[A]])
    test_close(
        'cheap_norm polyadic positive',
        cheap_norm(P),
        np.linalg.norm(A, 1),
        1e-15,
        1e-15,
        'the estimator is exact on non-negative matrices after its forced second iteration',
    )
    test_close(
        'cheap_norm polyadic block',
        cheap_norm(P, 2, 5),
        np.linalg.norm(A, 1),
        1e-15,
        1e-15,
        'the block estimator keeps the non-negative exactness property',
    )

    # Check rectangular polyadic sign-history dimensions
    R = np.array([[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]])
    P = Polyadic([[R]])
    test_close(
        'cheap_norm polyadic tall',
        cheap_norm(P),
        np.linalg.norm(R, 1),
        1e-15,
        1e-15,
        'tall rectangular polyadics use row-length sign vectors and column-length probes',
    )
    R = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    P = Polyadic([[R]])
    test_close(
        'cheap_norm polyadic wide',
        cheap_norm(P, 2, 5),
        np.linalg.norm(R, 1),
        1e-15,
        1e-15,
        'wide rectangular polyadics use row-length sign vectors and column-length probes',
    )

    # Check the Higham-Tisseur zero-sign convention
    Z = np.array([[-2.0, 0.0], [-1.0, 2.0]])
    P = Polyadic([[Z]])
    test_close(
        'cheap_norm polyadic zero sign',
        cheap_norm(P),
        np.linalg.norm(Z, 1),
        1e-15,
        1e-15,
        'zero phase entries are treated as one, as required by Algorithm 2.4',
    )

    # Check complex adjoint and phase handling
    Z = np.array([[-2.0, 0.0], [-1.0 + 1j, 2.0]])
    P = Polyadic([[Z]])
    test_close(
        'cheap_norm polyadic complex',
        cheap_norm(P),
        np.linalg.norm(Z, 1),
        1e-15,
        1e-15,
        'complex polyadic estimation uses conjugate transposes and unit phases',
    )

    # Check the block estimator lower-bound contract
    # DIV: 65a87550345cf8af006390
    rng_state = np.random.get_state()
    try:
        np.random.seed(1)
        Z = np.array([[0.0, -3.0, 2.0, 1.0], [4.0, 0.0, -1.0, 2.0], [-2.0, 5.0, 0.0, -4.0], [1.0, -1.0, 3.0, 0.0]])
        P = Polyadic([[Z]])
        est = cheap_norm(P, 3, 5)
        test_true(
            'cheap_norm polyadic lower bound',
            (est <= np.linalg.norm(Z, 1) + 1e-12) and (est > 0),
            'Algorithm 2.4 returns a positive lower bound not exceeding the exact one-norm',
        )
    finally:
        np.random.set_state(rng_state)

    # Check polyadic realness dispatch
    test_true(
        'polyadic isreal true',
        poly_isreal(Polyadic([[Z]])),
        'real polyadic cores are recognised without opening the Kronecker products',
    )
    test_true(
        'polyadic isreal false',
        not poly_isreal(Polyadic([[np.array([[1.0, 1j], [0.0, 2.0]])]])),
        'complex polyadic cores are recognised without opening the Kronecker products',
    )

    # Check identity and trace predicates
    test_true(
        'iseye true',
        iseye(sps.eye(3, format='csc')),
        'the sparse unit matrix is recognised as identity',
    )
    test_true(
        'iseye false',
        not iseye(np.array([[1.0, 0.0], [0.0, 2.0]])),
        'a diagonal matrix with a non-unit entry is not identity',
    )
    test_true(
        'istraceless true',
        istraceless(np.array([[1.0, 0.0], [0.0, -1.0]])),
        'zero trace matrices are traceless',
    )
    test_true('istraceless false', not istraceless(np.eye(2)), 'the unit matrix has non-zero trace')
    test_true('krondelta equal', krondelta(3, 3), 'Kronecker delta is true for equal integer labels')
    test_true('krondelta unequal', not krondelta(2, 3), 'Kronecker delta is false for unequal integer labels')

    # Check sparse block-diagonal assembly
    # KEEP: fc71d9070f7d3df9699de5
    S = sp_block_diag(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0], [6.0]]))
    S_ref = sps.csc_matrix(np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 6.0]]))
    test_close(
        'sp_block_diag explicit blocks',
        S,
        S_ref,
        1e-15,
        1e-15,
        'block diagonal assembly places inputs on the diagonal without mixing rows',
    )

    # Check row and column replication
    # DIV: 6158840d5c7478165d304d
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    test_close(
        'repcols',
        repcols(M, 1, 3),
        np.array([[1.0, 2.0, 2.0, 2.0, 3.0], [4.0, 5.0, 5.0, 5.0, 6.0]]),
        1e-15,
        1e-15,
        'repcols repeats selected columns in place',
    )
    test_close(
        'reprows',
        reprows(M, 0, 2),
        np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        1e-15,
        1e-15,
        'reprows repeats selected rows in place',
    )

    # Check sparse cleanup drops sub-tolerance elements
    spin_system: dict = {'sys': {}, 'tols': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['disable'] = []
    spin_system['sys']['enable'] = []
    spin_system['tols']['dense_matrix'] = 0.9
    spin_system['tols']['small_matrix'] = 10
    C = sps.csc_matrix(np.array([[1e-12, 1.0], [0.0, 2.0]]))
    C_obs = clean_up(spin_system, C, 1e-10)
    test_close(
        'clean_up sparse tolerance',
        C_obs,
        sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 2.0]])),
        1e-15,
        1e-15,
        'clean_up removes elements below the requested non-zero tolerance',
    )
