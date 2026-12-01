"""
Tests composite state generators in kernel/states. Syntax:

    test_states_composite_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks unit-state normalisation, two-spin singlet/triplet
projectors, four-spin product states, and partner-state enumeration.

Translated from test_states_composite_suite.m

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

from spintropy import four_spin_states, partner_state, singlet, state, triplet, unit_state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_states_composite_suite():
    """state helper functions must produce the textbook density operators."""

    # Build a one-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Check the Hilbert-space thermodynamic unit state
    test_close(
        'unit_state zeeman-hilb',
        unit_state(spin_system),
        sps.eye(2, format='csc'),
        1e-15,
        1e-15,
        'the Hilbert-space unit state is the identity density matrix',
    )

    # Check the Zeeman-Liouville unit vector normalisation
    # DIV: 052f97912a8bf3e68d8ae8
    bas['formalism'] = 'zeeman-liouv'
    spin_system = test_spin_system(sys, inter, bas)
    unit = sps.eye(2, format='csc').toarray().reshape(-1, 1, order='F')
    unit = unit / np.linalg.norm(unit)
    test_close(
        'unit_state zeeman-liouv',
        unit_state(spin_system),
        unit,
        1e-15,
        1e-15,
        'the Zeeman-Liouville unit state is the normalised vectorised identity',
    )

    # Build a two-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    nspins = 2
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][1][1] = 0
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Textbook two-spin wavefunctions in the Zeeman product basis
    alpha = np.array([[1.0], [0.0]])
    beta = np.array([[0.0], [1.0]])
    aa = np.kron(alpha, alpha)
    ab = np.kron(alpha, beta)
    ba = np.kron(beta, alpha)
    bb = np.kron(beta, beta)
    sing = (ab - ba) / np.sqrt(2)
    trip_zero = (ab + ba) / np.sqrt(2)

    # Check singlet and triplet projectors
    test_close(
        'singlet projector',
        singlet(spin_system, 0, 1),
        sing @ sing.conj().T,
        1e-14,
        1e-14,
        'the singlet state is |alpha beta-beta alpha><...|/2',
    )
    TU, T0, TD = triplet(spin_system, 0, 1)
    test_close(
        'triplet-up projector',
        TU,
        aa @ aa.conj().T,
        1e-14,
        1e-14,
        'the triplet-up state is |alpha alpha><alpha alpha|',
    )
    test_close(
        'triplet-zero projector',
        T0,
        trip_zero @ trip_zero.conj().T,
        1e-14,
        1e-14,
        'the triplet-zero state is |alpha beta+beta alpha><...|/2',
    )
    test_close(
        'triplet-down projector',
        TD,
        bb @ bb.conj().T,
        1e-14,
        1e-14,
        'the triplet-down state is |beta beta><beta beta|',
    )

    # Build a four-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0, 0, 0]}
    nspins = 4
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][1][2] = 0
    inter['coupling']['scalar'][2][3] = 0
    inter['coupling']['scalar'][3][3] = 0
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Check the product of two singlet projectors
    singlet_pair = sing @ sing.conj().T
    test_close(
        'four_spin_states S(x)S',
        four_spin_states(spin_system, [0, 1, 2, 3], 'S(x)S'),
        np.kron(singlet_pair, singlet_pair),
        1e-13,
        1e-13,
        'S(x)S is the tensor product of singlets on spins 1-2 and 3-4',
    )

    # Build a three-proton Hilbert-space spin system for partner-state enumeration
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0, 0]}
    nspins = 3
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][1][2] = 0
    inter['coupling']['scalar'][2][2] = 0
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Enumerate two partner spins that may each be E or Lz while spin 2 is L+
    # DIV: 456c54baff1abbd5c3d150
    A, descr = partner_state(spin_system, [['L+', 1]], [[['E', 'Lz'], [0, 2]]])
    expected_descr = [
        ['E', 'L+', 'E'],
        ['Lz', 'L+', 'E'],
        ['E', 'L+', 'Lz'],
        ['Lz', 'L+', 'Lz'],
    ]
    # DIV: d0a7be2b4525e6d0f020a2
    test_true(
        'partner_state descriptor order',
        descr == expected_descr,
        'partner_state() enumerates the Cartesian product of allowed partner states',
    )

    # Check every enumerated partner state against a direct state() call
    full_spin_list = [0, 1, 2]
    for n in range(1, len(expected_descr) + 1):
        rho_ref = state(spin_system, expected_descr[n - 1], full_spin_list)
        test_close(
            f'partner_state element {n}',
            A[n - 1],
            rho_ref,
            1e-14,
            1e-14,
            'each partner-state descriptor must map to the corresponding direct product state',
        )
