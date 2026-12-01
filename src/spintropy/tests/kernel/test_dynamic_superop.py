"""
Tests superop() sparse-XYZ spherical-tensor product operators. Syntax:

    test_dynamic_superop()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the unit-operator shortcut, direct commutator and
anticommutator identities, and Lz spherical-tensor projection eigenvalues.

Translated from test_dynamic_superop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import lin2lm, superop
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_superop():
    """superop() must produce sparse XYZ product superoperators consistent with angular-momentum algebra."""

    # Build a two-spin spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '13C']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    matrix_dim = spin_system['bas']['basis'].shape[0]

    # Check the inactive-spin shortcut returns the full identity
    A_unit = local_xyz_to_sparse(superop(spin_system, np.array([0, 0]), 'left'), matrix_dim)
    test_close(
        'superop unit shortcut',
        A_unit,
        sps.eye(matrix_dim),
        1e-15,
        1e-15,
        'an all-zero opspec must map to the unit operator over the full basis',
    )

    # Build left, right, commutator, and anticommutator forms for Lz on spin 1
    A_left = local_xyz_to_sparse(superop(spin_system, np.array([2, 0]), 'left'), matrix_dim)
    A_right = local_xyz_to_sparse(superop(spin_system, np.array([2, 0]), 'right'), matrix_dim)
    A_comm = local_xyz_to_sparse(superop(spin_system, np.array([2, 0]), 'comm'), matrix_dim)
    A_acomm = local_xyz_to_sparse(superop(spin_system, np.array([2, 0]), 'acomm'), matrix_dim)

    # Check algebraic side-product identities
    test_close(
        'superop comm identity',
        A_comm,
        A_left - A_right,
        1e-15,
        1e-15,
        'a commutator superoperator must equal left multiplication minus right multiplication',
    )
    test_close(
        'superop acomm identity',
        A_acomm,
        A_left + A_right,
        1e-15,
        1e-15,
        'an anticommutator superoperator must equal left multiplication plus right multiplication',
    )

    # Check the Lz commutator eigenvalues on irreducible tensor projections
    # DIV: 61928dfb74de4ad7541f4b
    basis_col = np.asarray(spin_system['bas']['basis'][:, 0].toarray()).ravel()
    _, m_proj = lin2lm(basis_col)
    test_close(
        'superop Lz projection eigenvalues',
        A_comm.diagonal(),
        m_proj,
        1e-15,
        1e-15,
        'the commutator [Lz,T(l,m)] must return m*T(l,m) on the active spin',
    )

    # Exercise a two-spin product operator through the multi-spin path
    A_left = local_xyz_to_sparse(superop(spin_system, np.array([2, 2]), 'left'), matrix_dim)
    A_right = local_xyz_to_sparse(superop(spin_system, np.array([2, 2]), 'right'), matrix_dim)
    A_comm = local_xyz_to_sparse(superop(spin_system, np.array([2, 2]), 'comm'), matrix_dim)
    test_close(
        'superop product comm identity',
        A_comm,
        A_left - A_right,
        1e-15,
        1e-15,
        'multi-spin product commutators must obey the same sided-product identity',
    )
    test_true(
        'superop product sparsity',
        A_comm.nnz > 0 and A_comm.nnz < matrix_dim**2,
        'the two-spin product superoperator must be non-zero and sparse in the tensor basis',
    )


def local_xyz_to_sparse(xyz: np.ndarray, matrix_dim: int | np.integer) -> sps.csc_matrix:
    """Convert Spinach XYZ sparse triples into scipy sparse storage.

    DIV: ec62d8c30adb683a418a9c

    Parameters
    ----------
    xyz : ndarray
        Three-column array of row indices, column indices and values, as
        returned by ``superop``.

    matrix_dim : int
        Side length of the square superoperator.

    Returns
    -------
    A : scipy.sparse.csc_matrix
        The superoperator in compressed sparse column storage.
    """

    # Convert Spinach XYZ sparse triples into scipy sparse storage
    # DIV: d096cf3a98678f5eb093f5
    A = sps.csc_matrix(
        (
            np.asarray(xyz[:, 2], dtype=complex),
            (np.real(xyz[:, 0]).astype(int), np.real(xyz[:, 1]).astype(int)),
        ),
        shape=(matrix_dim, matrix_dim),
    )

    # Store no numerical zeros
    # DIV: a96ec26951811b60cbc41d
    A.eliminate_zeros()

    return A
