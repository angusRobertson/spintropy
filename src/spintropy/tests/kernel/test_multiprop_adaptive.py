"""
Tests adaptive repeated propagator application. Syntax:

    test_multiprop_adaptive()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks binary adaptive squaring in multiprop() against explicit
matrix-power references for state vectors and density matrices, and
verifies clean-up after propagator squaring.

Translated from test_multiprop_adaptive.m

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
import scipy.sparse.linalg as spla

from spintropy import multiprop, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_multiprop_adaptive():
    """multiprop() must apply propagators repeatedly by binary adaptive squaring."""

    # Build the minimum Spinach system fields required by clean_up()
    spin_system: dict = {'sys': {}, 'bas': {}, 'tols': {}}
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    spin_system['tols']['prop_chop'] = 0
    spin_system['tols']['dense_matrix'] = 0.15
    spin_system['tols']['small_matrix'] = 200

    # Define a non-normal sparse propagator and a state vector
    P = sps.csc_matrix(np.array([[0.90, 0.10, 0.00], [0.00, 0.80, 0.20], [0.05, 0.00, 0.70]]))
    rho = np.array([[1.0], [2.0], [3.0]])
    N = np.uint64(13)

    # Compare state-vector propagation with an explicit matrix power
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = spla.matrix_power(P, int(N)) @ rho
    test_close(
        'state vector propagation',
        rho_obs,
        rho_ref,
        1e-14,
        1e-14,
        'Liouville-space and wavefunction states are propagated by left multiplication',
    )

    # Define a diagonal sparse propagator and a state vector
    P = sps.spdiags(np.array([0.95, 0.80, 0.65]), 0, 3, 3, format='csc')
    rho = np.array([[1.0], [2.0], [3.0]])
    N = np.uint64(11)

    # Compare sparse diagonal state-vector propagation with a matrix-power reference
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = spla.matrix_power(P, int(N)) @ rho
    test_close(
        'sparse diagonal vector propagation',
        rho_obs,
        rho_ref,
        1e-14,
        1e-14,
        'sparse diagonal propagators follow the generic squaring path',
    )

    # Define a square Liouville-space vector stack
    P = sps.csc_matrix(np.array([[0.90, 0.10, 0.00], [0.00, 0.80, 0.20], [0.05, 0.00, 0.70]]))
    rho = np.eye(3)
    N = np.uint64(5)

    # Compare vector-stack propagation with an explicit matrix-power reference
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = spla.matrix_power(P, int(N)) @ rho
    test_close(
        'square Liouville vector-stack propagation',
        rho_obs,
        rho_ref,
        1e-14,
        1e-14,
        'Liouville-space vector stacks are propagated by left multiplication',
    )

    # Check the zero-step shortcut
    rho_obs = multiprop(spin_system, P, rho, 0)
    test_close(
        'zero-step propagation',
        rho_obs,
        rho,
        1e-15,
        1e-15,
        'zero applications of a propagator leave the state unchanged',
    )

    # Check scalar vector branch consistency
    spin_system['bas']['formalism'] = 'zeeman-wavef'
    rho_obs = multiprop(spin_system, 0.5, 2.0, 3)
    # DIV: 1d5d3ea7dbd253e6089f14
    test_close(
        'scalar vector propagation',
        rho_obs,
        np.array([[0.25]]),
        1e-15,
        1e-15,
        'one-dimensional state vectors follow the vector propagation branch',
    )

    # Define a Hilbert-space unitary propagator and a density matrix
    spin_system['bas']['formalism'] = 'zeeman-hilb'
    S = pauli(2)
    H = 2 * np.pi * (0.30 * S['x'] + 0.70 * S['z'])
    P = sla.expm((-1j * H * 0.125).toarray())
    rho = S['x'] + 0.25 * S['y'] + 0.10 * S['z']
    N = 15

    # Compare density-matrix propagation with an explicit matrix power
    P_ref = np.linalg.matrix_power(P, N)
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = P_ref @ rho @ P_ref.conj().T
    test_close(
        'density matrix propagation',
        rho_obs,
        rho_ref,
        1e-13,
        1e-13,
        'Hilbert-space density matrices are propagated by left and right multiplication',
    )

    # Define a sparse non-unitary propagator and a sparse density matrix
    P = sps.csc_matrix(np.array([[0.90, 0.10, 0.00], [0.00, 0.80, 0.20], [0.05, 0.00, 0.70]]))
    rho = sps.csc_matrix(np.array([[1.0, 0.2, 0.0], [0.2, 0.6, 0.1], [0.0, 0.1, 0.4]]))
    N = np.uint64(6)

    # Compare sparse density-matrix propagation with an explicit matrix power
    P_ref = spla.matrix_power(P, int(N))
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = P_ref @ rho @ P_ref.conj().T
    test_close(
        'sparse density propagation',
        rho_obs,
        rho_ref,
        1e-14,
        1e-14,
        'sparse Hilbert-space density matrices follow direct binary-power action',
    )

    # Define a diagonal sparse propagator and a density matrix
    P = sps.spdiags(np.exp(1j * np.array([0.10, 0.20, 0.30])), 0, 3, 3, format='csc')
    rho = np.array([[1.0, 0.2 + 0.1j, 0.0], [0.2 - 0.1j, 0.6, 0.1], [0.0, 0.1, 0.4]])
    N = np.uint64(7)

    # Compare sparse diagonal density-matrix propagation with an explicit matrix power
    P_ref = spla.matrix_power(P, int(N))
    rho_obs = multiprop(spin_system, P, rho, N)
    rho_ref = P_ref @ rho @ P_ref.conj().T
    test_close(
        'sparse diagonal density propagation',
        rho_obs,
        rho_ref,
        1e-13,
        1e-13,
        'sparse diagonal propagators follow the generic density-matrix path',
    )

    # Enable clean-up after propagator squaring
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    spin_system['tols']['prop_chop'] = 1e-6

    # Check cleanup after state-vector branch squaring
    P = sps.eye(2, format='csc') + sps.csc_matrix(np.array([[0.0, 1e-8], [0.0, 0.0]]))
    rho = np.array([[0.0], [1.0]])
    rho_obs = multiprop(spin_system, P, rho, 4)
    rho_ref = np.array([[0.0], [1.0]])
    test_close(
        'squaring cleanup',
        rho_obs,
        rho_ref,
        1e-15,
        1e-15,
        'small elements generated by propagator squaring are removed',
    )

    # Check row-vector rejection
    caught = False
    try:
        # KEEP: c9d0291b1bd5da7f2c2f26
        multiprop(spin_system, P, np.array([[1.0, 0.0]]), 3)
    except Exception:
        caught = True

    test_true('row vector rejection', caught, 'row vectors are not valid Spinach state vectors')
