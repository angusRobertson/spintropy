"""
Tests dynamic state-filter front-end kernels on compact spin systems. Syntax:

    test_dynamic_filter_frontends()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises coherence(), correlation(), decouple(), homospoil(),
and spinlock() on small spherical-tensor Liouville-space systems with
analytically known surviving state components.

Translated from test_dynamic_filter_frontends.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, coherence, correlation, decouple, hamiltonian, homospoil, operator, spinlock, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_filter_frontends():
    """state-selection front ends must keep exactly the intended basis components."""

    # Check analytical coherence and correlation filters
    local_test_coherence_correlation()

    # Check analytical decoupling of a coupled spin system
    local_test_decoupling()

    # Check homospoil zero-quantum and longitudinal filters
    local_test_homospoil()

    # Check analytical spin-lock projection along both transverse axes
    local_test_spinlock()


def local_test_coherence_correlation():
    """Check analytical coherence and correlation filters."""

    # Build a heteronuclear spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '13C']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1.0, 2.0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 10.0
    inter['coupling']['scalar'][1][1] = 0.0
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Construct physical single- and two-spin state components
    rho_hz = state(spin_system, 'Lz', '1H')
    rho_cz = state(spin_system, 'Lz', '13C')
    rho_hp_cz = state(spin_system, ['L+', 'Lz'], [0, 1])
    rho_hm_cz = state(spin_system, ['L-', 'Lz'], [0, 1])
    rho_hz_cz = state(spin_system, ['Lz', 'Lz'], [0, 1])

    # Select only the proton plus-one coherence from a mixed stack
    rho_stack = sps.hstack([rho_hp_cz + rho_hm_cz, 2 * rho_hp_cz + 3 * rho_hm_cz])
    rho_keep = sps.hstack([rho_hp_cz, 2 * rho_hp_cz])
    rho_obs = coherence(spin_system, rho_stack, [['1H', 1]])
    test_close(
        'coherence isotope selection',
        rho_obs,
        rho_keep,
        1e-14,
        1e-14,
        'coherence() must retain only the requested proton coherence order',
    )

    # Select only one-spin correlations from all spins
    rho_mix = rho_hz + 2 * rho_cz + 3 * rho_hz_cz
    rho_obs = correlation(spin_system, rho_mix, [1], 'all')
    rho_keep = rho_hz + 2 * rho_cz
    test_close(
        'correlation all-spin selection',
        rho_obs,
        rho_keep,
        1e-14,
        1e-14,
        'correlation() must retain one-spin terms and reject two-spin order',
    )

    # Select only carbon-local terms using the numeric spin-list path
    # DIV: 7cc3682ddc1e8ae2cf9a9a
    rho_obs = correlation(spin_system, rho_mix, [1], [1])
    rho_keep = 2 * rho_cz + 3 * rho_hz_cz
    test_close(
        'correlation numeric spin selection',
        rho_obs,
        rho_keep,
        1e-14,
        1e-14,
        'correlation() must honour numeric spin lists when counting correlations',
    )


def local_test_decoupling():
    """Check analytical decoupling of a coupled spin system."""

    # Build a coupled heteronuclear system and request the NMR Hamiltonian
    spin_system = local_heteronuclear_system()
    spin_system = assume(spin_system, 'nmr')
    # DIV: bb4fda30da188992c71617
    H, _ = hamiltonian(spin_system)

    # Build a state with carbon-local and proton-carbon terms present
    rho_h = state(spin_system, 'Lz', '1H')
    rho_c = state(spin_system, 'Lz', '13C')
    rho_hc = state(spin_system, ['Lz', 'Lz'], [0, 1])
    rho = rho_h + 2 * rho_c + 3 * rho_hc

    # Decouple carbon by isotope name
    H_obs, rho_obs = decouple(spin_system, H, rho, ['13C'])
    test_close(
        'decoupled state by name',
        rho_obs,
        rho_h,
        1e-14,
        1e-14,
        'decouple() must remove every state component involving the named spin',
    )

    # Check that rows and columns touching carbon have been removed
    # DIV: eaee2ea2cde85b1507fe74
    carbon_mask = _dense(spin_system['bas']['basis'][:, 1]).ravel() != 0
    zero_rows = np.linalg.norm(_dense(H_obs[carbon_mask, :]), 1)
    zero_cols = np.linalg.norm(_dense(H_obs[:, carbon_mask]), 1)
    test_close(
        'decoupled Liouvillian rows',
        zero_rows + zero_cols,
        0,
        1e-14,
        1e-14,
        'decouple() must zero Liouvillian rows and columns involving the decoupled spin',
    )

    # Decouple carbon by numeric spin index
    _, rho_obs = decouple(spin_system, H, rho, [1])
    test_close(
        'decoupled state by index',
        rho_obs,
        rho_h,
        1e-14,
        1e-14,
        'decouple() must accept numeric spin indices as well as isotope names',
    )


def local_test_homospoil():
    """Check homospoil zero-quantum and longitudinal filters."""

    # Build a homonuclear two-spin system with genuine zero-quantum states
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0.0, 0.0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 0.0
    inter['coupling']['scalar'][1][1] = 0.0
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Mix longitudinal, zero-quantum, and double-quantum components
    rho_long = state(spin_system, ['Lz', 'Lz'], [0, 1])
    rho_zq = state(spin_system, ['L+', 'L-'], [0, 1])
    rho_dq = state(spin_system, ['L+', 'L+'], [0, 1])
    rho_mix = rho_long + 2 * rho_zq + 3 * rho_dq

    # Keep zero-quantum coherences under the experimental approximation
    rho_obs = homospoil(spin_system, rho_mix, 'keep')
    rho_keep = rho_long + 2 * rho_zq
    test_close(
        'homospoil zero-quantum keep',
        rho_obs,
        rho_keep,
        1e-14,
        1e-14,
        'homospoil() keep mode must retain zero-quantum coherences and longitudinal terms',
    )

    # Destroy zero-quantum coherences for the strict longitudinal projection
    rho_obs = homospoil(spin_system, rho_mix, 'destroy')
    test_close(
        'homospoil zero-quantum destroy',
        rho_obs,
        rho_long,
        1e-14,
        1e-14,
        'homospoil() destroy mode must retain only longitudinal spherical tensors',
    )


def local_test_spinlock():
    """Check analytical spin-lock projection along both transverse axes."""

    # Build a one-spin system for analytical transverse locking
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    spin_system = assume(spin_system, 'nmr')

    # Prepare Cartesian generators and a mixed transverse-longitudinal state
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')
    rho_x = state(spin_system, 'Lx', '1H')
    rho_y = state(spin_system, 'Ly', '1H')
    rho_z = state(spin_system, 'Lz', '1H')
    rho_mix = rho_x + 2 * rho_y + 3 * rho_z

    # Lock along X and compare against the retained X magnetisation
    rho_obs = spinlock(spin_system, Lx, Ly, rho_mix, 'X')
    test_close(
        'spinlock X projection',
        rho_obs,
        rho_x,
        1e-13,
        1e-13,
        'spinlock() along X must destroy Y and Z components in the locked frame',
    )

    # Lock along Y and compare against the retained Y magnetisation
    rho_obs = spinlock(spin_system, Lx, Ly, rho_mix, 'Y')
    test_close(
        'spinlock Y projection',
        rho_obs,
        2 * rho_y,
        1e-13,
        1e-13,
        'spinlock() along Y must destroy X and Z components in the locked frame',
    )


def local_heteronuclear_system():
    """Build the common heteronuclear spherical-tensor test system."""

    # Build the common heteronuclear spherical-tensor test system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '13C']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1.0, 2.0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 10.0
    inter['coupling']['scalar'][1][1] = 0.0
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Bring a basis column or a Liouvillian block to a dense array.

    The logical-mask row indexing and the 1-norm need a dense array.

    Parameters
    ----------
    matrix : numpy.ndarray or scipy sparse matrix
        A basis column, or a row/column block of the Liouvillian.

    Returns
    -------
    numpy.ndarray
        The same block as a dense array.
    """

    # Sparse blocks densify; dense ones pass through unchanged
    if sps.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)
