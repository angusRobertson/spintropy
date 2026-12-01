"""
Tests state-constructor helper functions. Syntax:

    test_state_constructor_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks unit, thermal, singlet/triplet, partner, deuteron-pair,
four-spin, and zero-field triplet state constructors using projector and
normalisation identities.

Translated from test_state_constructor_suite.m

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
    deut_pair,
    equilibrium,
    four_spin_states,
    partner_state,
    singlet,
    state,
    stateinfo,
    triplet,
    unit_state,
    zftrip,
    num2str,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_state_constructor_suite():
    """state constructors must produce correctly normalised physical density objects."""

    # One-spin Hilbert and Liouville unit states have known forms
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
    test_close(
        'unit_state zeeman-hilb',
        unit_state(spin_h),
        sps.eye(2, format='csc'),
        1e-15,
        1e-15,
        'Hilbert-space unit state is the sparse unit density matrix',
    )
    test_close(
        'equilibrium zero Hamiltonian',
        equilibrium(spin_h, np.zeros((2, 2))),
        sps.eye(2, format='csc') / 2,
        1e-14,
        1e-14,
        'a zero Hamiltonian has the maximally mixed thermal state at finite temperature',
    )
    bas['formalism'] = 'zeeman-liouv'
    spin_l = test_spin_system(sys, inter, bas)

    # Stretch the unit matrix column by column
    # DIV: 8f868f9358c92c7e47c509
    unit_zeeman = sps.eye(2, format='csc')
    unit_zeeman = unit_zeeman.toarray().reshape(-1, 1, order='F') / np.sqrt(2)
    test_close(
        'unit_state zeeman-liouv',
        unit_state(spin_l),
        unit_zeeman,
        1e-15,
        1e-15,
        'Zeeman Liouville unit state is the Frobenius-normalised stretched unit matrix',
    )
    bas['formalism'] = 'sphten-liouv'
    spin_s = test_spin_system(sys, inter, bas)
    unit_s = unit_state(spin_s)
    test_close(
        'unit_state sphten-liouv first component',
        unit_s,
        sps.csc_matrix(([1.0], ([0], [0])), shape=(spin_s['bas']['basis'].shape[0], 1)),
        1e-15,
        1e-15,
        'spherical-tensor Liouville unit state is the T(0,0) population basis vector',
    )
    stateinfo(spin_s, unit_s, 1)
    test_true(
        'stateinfo sphten-liouv smoke',
        True,
        'stateinfo must accept a valid spherical-tensor state vector and population count',
    )

    # Two-spin singlet and triplet constructors must form four orthogonal projectors summing to identity
    sys2 = {}
    sys2['magnet'] = 0
    sys2['isotopes'] = ['1H', '1H']
    inter2 = {}
    inter2['zeeman'] = {'scalar': [0, 0]}
    bas2 = {}
    bas2['formalism'] = 'zeeman-hilb'
    bas2['approximation'] = 'none'
    spin2 = test_spin_system(sys2, inter2, bas2)

    # Build the singlet and triplet states of the two protons
    # DIV: 01cfe138ac867493d0f32d
    S = singlet(spin2, 0, 1)
    TU, T0, TD = triplet(spin2, 0, 1)
    test_close('singlet trace', _trace(S), 1, 1e-14, 1e-14, 'a pure two-spin singlet density matrix has unit trace')
    test_close(
        'triplet traces',
        np.array([_trace(TU), _trace(T0), _trace(TD)]),
        np.array([1, 1, 1]),
        1e-14,
        1e-14,
        'each triplet projection is a unit-trace density matrix',
    )
    test_close(
        'singlet triplet completeness',
        S + TU + T0 + TD,
        sps.eye(4, format='csc'),
        1e-14,
        1e-14,
        'singlet plus three triplet projectors resolve the two-spin identity',
    )
    test_close(
        'singlet projector idempotence',
        S @ S,
        S,
        1e-14,
        1e-14,
        'the singlet density matrix is a rank-one projector',
    )
    test_close(
        'triplet zero orthogonality',
        _trace(S @ T0),
        0,
        1e-14,
        1e-14,
        'singlet and triplet subspaces are orthogonal',
    )

    # partner_state must enumerate all requested partner-state combinations
    sys3 = {}
    sys3['magnet'] = 0
    sys3['isotopes'] = ['1H', '1H', '1H']
    inter3 = {}
    inter3['zeeman'] = {'scalar': [0, 0, 0]}
    spin3 = test_spin_system(sys3, inter3, bas2)
    A, descr = partner_state(spin3, [['L+', 1]], [[['E', 'Lz'], [0, 2]]])
    test_close(
        'partner_state combination count',
        len(A),
        4,
        0,
        0,
        'two binary partner spins generate four product-state combinations',
    )
    for n in range(1, len(A) + 1):
        test_close(
            'partner_state descriptor ' + num2str(n),
            A[n - 1],
            state(spin3, descr[n - 1], [0, 1, 2]),
            1e-14,
            1e-14,
            'each partner_state descriptor must reproduce the corresponding Spinach state',
        )

    # Four-spin singlet-singlet state must match the explicit product of two two-spin singlets
    sys4 = {}
    sys4['magnet'] = 0
    sys4['isotopes'] = ['1H', '1H', '1H', '1H']
    inter4 = {}
    inter4['zeeman'] = {'scalar': [0, 0, 0, 0]}
    spin4 = test_spin_system(sys4, inter4, bas2)
    spin2a = test_spin_system(sys2, inter2, bas2)
    SS_ref = sps.kron(singlet(spin2a, 0, 1), singlet(spin2a, 0, 1), format='csc')
    SS = four_spin_states(spin4, [0, 1, 2, 3], 'S(x)S')
    test_close(
        'four_spin_states SxS',
        SS,
        SS_ref,
        1e-14,
        1e-14,
        'the four-spin S(x)S state is the direct product of two spin-half singlet projectors',
    )

    # Spin-1 pair states must resolve the nine-dimensional Hilbert identity
    sysd = {}
    sysd['magnet'] = 0
    sysd['isotopes'] = ['2H', '2H']
    interd = {}
    interd['zeeman'] = {'scalar': [0, 0]}
    spind = test_spin_system(sysd, interd, bas2)

    # deut_pair always returns five outputs, and the last two are not used here
    # DIV: 421b14d28ca93591d77cc5
    Sd, Td, Qd, _, _ = deut_pair(spind, 0, 1)
    projector_sum = Sd
    for n in range(len(Td)):
        projector_sum = projector_sum + Td[n]
    for n in range(len(Qd)):
        projector_sum = projector_sum + Qd[n]
    test_close(
        'deut_pair completeness',
        projector_sum,
        sps.eye(9, format='csc'),
        1e-12,
        1e-12,
        'spin-1 singlet, triplet, and quintet projectors resolve the pair Hilbert space',
    )

    # cellfun(@trace,...) with the default UniformOutput returns a numeric row
    # DIV: 2d8e2932f1b4b3c9582eac
    test_close(
        'deut_pair traces',
        np.array([_trace(Sd)] + [_trace(matrix) for matrix in Td] + [_trace(matrix) for matrix in Qd]),
        np.concatenate(([1], np.ones(3), np.ones(5))),
        1e-12,
        1e-12,
        'all deuteron-pair population states are unit-trace projectors',
    )

    # Zero-field triplet projection must preserve density-matrix trace and Hermiticity
    syse = {}
    syse['magnet'] = 0
    syse['isotopes'] = ['E3']
    intere = {}
    intere['zeeman'] = {'scalar': [0]}
    spine = test_spin_system(syse, intere, bas2)
    ZFS = np.diag([-1, 0, 1]) * 1e6
    Z = np.eye(3) * 28e9
    rho_zf = zftrip(spine, ZFS, np.array([0.2, 0.3, 0.5]), Z, 0.01, 0)
    test_close(
        'zftrip trace',
        _trace(rho_zf),
        1,
        1e-12,
        1e-12,
        'zero-field triplet population projection must preserve unit trace',
    )

    # Hermiticity is checked against the conjugate transpose, not the plain transpose
    # DIV: 5771f451884227043216c9
    test_close(
        'zftrip Hermiticity',
        rho_zf,
        rho_zf.conj().T,
        1e-12,
        1e-12,
        'projected zero-field triplet density matrix must be Hermitian',
    )


def _trace(matrix: np.ndarray | sps.spmatrix) -> complex | np.number:
    """Sum of the main diagonal, for either a dense or a sparse square matrix."""

    # Sparse matrices have no np.trace, so sum the extracted diagonal
    if sps.issparse(matrix):
        return matrix.diagonal().sum()

    # Dense arrays go through numpy, with anything matrix-like normalised first
    return np.asarray(matrix).trace()
