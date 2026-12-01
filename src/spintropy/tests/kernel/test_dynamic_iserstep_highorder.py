"""
Tests nonlinear high-order iserstep branches. Syntax:

    test_dynamic_iserstep_highorder()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks zero-step handling, nonlinear generator execution, and
agreement of high-order Lie and RKMK branches against a refined DP8
reference on a compact Hilbert-space problem.

Translated from test_dynamic_iserstep_highorder.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import iserstep, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_iserstep_highorder():
    """high-order Lie and RKMK solvers must execute nonlinear generators while preserving density-matrix invariants."""

    # Build a one-proton Hilbert-space spin system
    spin_system = local_hilb_system()
    S = pauli(2)
    Sx = S['x']
    Sy = S['y']
    Sz = S['z']

    # Build a Hermitian density matrix with non-zero coherences
    rho = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]])

    # Define a mildly nonlinear, non-commuting Hamiltonian field
    H0 = 0.31 * Sx + 0.17 * Sz
    H1 = -0.23 * Sy + 0.05 * Sx
    H2 = 0.11 * Sx - 0.07 * Sz
    Lfun = lambda t, state: H0 + np.sin(4 * t) * H1 + 0.2 * np.real(_trace(Sz @ state)) * H2
    dt = 5e-3

    # Check the explicit zero-time shortcut in LG4A
    rho_zero = iserstep(spin_system, [Lfun, 0, 'LG4A'], rho, 0)
    test_close(
        'iserstep LG4A zero step',
        rho_zero,
        rho,
        1e-15,
        1e-15,
        'the LG4A branch must return the input state for a zero time step',
    )

    # Build a refined DP8 reference using two half steps
    rho_ref = iserstep(spin_system, [Lfun, 0, 'RKMK-DP8'], rho, dt / 2)
    rho_ref = iserstep(spin_system, [Lfun, dt / 2, 'RKMK-DP8'], rho_ref, dt / 2)

    # Exercise nonlinear high-order branches against the refined reference
    methods = ['LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8', 'RKMK-RKF45']
    tolerances = np.array([5e-8, 5e-8, 5e-9, 5e-10, 5e-9])
    for n in range(len(methods)):
        # Take one nonlinear Lie step with this method
        rho_obs = iserstep(spin_system, [Lfun, 0, methods[n]], rho, dt)

        # Compare to the refined high-order reference
        test_close(
            'iserstep nonlinear ' + methods[n],
            rho_obs,
            rho_ref,
            tolerances[n],
            tolerances[n],
            'nonlinear high-order branches agree with a refined DP8 reference on a short time step',
        )

        # Check density-matrix invariants preserved by unitary propagation
        test_close(
            'iserstep trace ' + methods[n],
            _trace(rho_obs),
            _trace(rho),
            1e-12,
            1e-12,
            'unitary Hamiltonian propagation preserves the density-matrix trace',
        )
        test_close(
            'iserstep Hermiticity ' + methods[n],
            rho_obs,
            rho_obs.conj().T,
            1e-12,
            1e-12,
            'unitary Hamiltonian propagation preserves Hermiticity',
        )


def local_hilb_system() -> dict:
    """Local quiet one-spin Hilbert-space test system."""

    # Specify the spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Specify a full Hilbert basis
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Build the quiet regression-test system
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def _trace(matrix: np.ndarray | sps.spmatrix) -> complex | np.number:
    """Sum of the main diagonal, for either a dense or a sparse square matrix."""

    # Sparse matrices have no np.trace, so sum the extracted diagonal
    if sps.issparse(matrix):
        return matrix.diagonal().sum()

    # Dense arrays go through numpy, with anything matrix-like normalised first
    return np.asarray(matrix).trace()
