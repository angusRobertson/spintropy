"""
Tests thermal equilibrium state construction paths. Syntax:

    test_dynamic_state_equilibrium_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Hilbert-space, Zeeman-Liouville, and oriented-Hamiltonian
thermal equilibrium construction against direct Boltzmann references.

Translated from test_dynamic_state_equilibrium_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import equilibrium, orientation
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_state_equilibrium_suite():
    """equilibrium() must produce normalised Boltzmann states in supported formalisms."""

    # Build a one-spin Hilbert-space system with finite temperature
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    inter['temperature'] = 300
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_h = test_spin_system(sys, inter, bas)

    # Set an explicit non-degenerate Hamiltonian in angular frequency units
    H = 2 * np.pi * np.diag([-5e11, 3e11])
    beta = spin_h['tols']['hbar'] / (spin_h['tols']['kbol'] * spin_h['rlx']['temperature'])
    rho_ref = sla.expm(-beta * H)
    rho_ref = rho_ref / np.trace(rho_ref)

    # Compare Hilbert-space equilibrium to the direct Boltzmann density matrix
    rho_h = equilibrium(spin_h, H)
    test_close(
        'Hilbert Boltzmann state',
        rho_h,
        rho_ref,
        1e-13,
        1e-13,
        'Hilbert-space thermal equilibrium is exp(-beta H)/Tr[exp(-beta H)]',
    )
    test_close(
        'Hilbert trace normalisation',
        _trace(rho_h),
        1,
        1e-13,
        1e-13,
        'a density matrix returned by equilibrium() must have unit trace',
    )
    test_close(
        'Hilbert Hermiticity',
        rho_h,
        rho_h.conj().T,
        1e-13,
        1e-13,
        'a Boltzmann density matrix of a Hermitian Hamiltonian is Hermitian',
    )

    # Build the matching Zeeman-Liouville system
    bas['formalism'] = 'zeeman-liouv'
    spin_l = test_spin_system(sys, inter, bas)

    # Compare left-product Liouville equilibrium to the vectorised density matrix
    H_left = sps.kron(sps.eye(2, format='csc'), H, format='csc')
    rho_l = equilibrium(spin_l, H_left)
    test_close(
        'Zeeman-Liouville Boltzmann state',
        rho_l,
        rho_ref.reshape(-1, 1, order='F'),
        1e-13,
        1e-13,
        'left-product Liouville equilibrium must match the vectorised Hilbert density matrix',
    )

    # Build a minimal anisotropic Hamiltonian cell for the orientation branch
    # DIV: 2c71f071e0cad2988d3d03
    Q = [[[sps.csc_matrix((2, 2)) for _ in range(3)] for _ in range(3)]]
    Q[0][1][1] = sps.csc_matrix(2 * np.pi * np.diag([2e11, -2e11]))
    euler_angles = [0, 0, 0]
    H_oriented = np.asarray(H + orientation(Q, euler_angles))

    # Compare the four-argument branch to the explicitly oriented Hamiltonian
    rho_orient = equilibrium(spin_h, H, Q, euler_angles)
    rho_direct = equilibrium(spin_h, H_oriented)
    test_close(
        'oriented equilibrium branch',
        rho_orient,
        rho_direct,
        1e-13,
        1e-13,
        'the oriented branch must thermalise H+orientation(Q,euler_angles)',
    )


def _trace(matrix: np.ndarray | sps.spmatrix) -> complex | np.number:
    """Sum of the main diagonal, for either a dense or a sparse square matrix."""

    # Sparse matrices have no np.trace, so sum the extracted diagonal
    if sps.issparse(matrix):
        return matrix.diagonal().sum()

    # Dense arrays go through numpy, with anything matrix-like normalised first
    return np.asarray(matrix).trace()
