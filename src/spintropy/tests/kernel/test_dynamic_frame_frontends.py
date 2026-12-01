"""
Tests frame-transformation and averaging front-end kernels. Syntax:

    test_dynamic_frame_frontends()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises carrier(), frqoffset(), rotframe(), average(), and
orientation() on compact systems and analytically controlled limiting
cases.

Translated from test_dynamic_frame_frontends.m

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

from spintropy import assume, average, carrier, frqoffset, operator, orientation, rotframe, wigner
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_frame_frontends():
    """frame-transformation helpers must preserve exact algebraic limits."""

    # Check carrier Hamiltonian operator-type algebra
    local_test_carrier()

    # Check single-channel and duplicate-channel frequency offsets
    local_test_frqoffset()

    # Check the zeroth-order rotating-frame transformation
    local_test_rotframe()

    # Check average-Hamiltonian and Krylov-Bogolyubov branches
    local_test_average()

    # Check explicit non-zero-angle rotational-basis contraction
    local_test_orientation()


def local_test_carrier():
    """Check carrier Hamiltonian operator-type algebra."""

    # Build a heteronuclear Liouville-space system with non-zero carriers
    spin_system = local_sphten_system()
    basefrqs = spin_system['inter']['basefrqs']

    # Evaluate all Liouville-space operator-type paths for the proton carrier
    C_left = carrier(spin_system, '1H', 'left')
    C_right = carrier(spin_system, '1H', 'right')
    C_comm = carrier(spin_system, '1H', 'comm')
    C_acomm = carrier(spin_system, '1H', 'acomm')

    # Compare commutator and anticommutator algebra against side products
    test_close(
        'carrier commutator algebra',
        C_comm,
        C_left - C_right,
        1e-8,
        1e-14,
        'carrier() comm mode must equal left-minus-right side products',
    )
    test_close(
        'carrier anticommutator algebra',
        C_acomm,
        C_left + C_right,
        1e-8,
        1e-14,
        'carrier() acomm mode must equal left-plus-right side products',
    )

    # Compare isotope-specific and all-spin carrier selection
    C_all = carrier(spin_system, 'all', 'comm')
    C_ref = carrier(spin_system, '1H', 'comm') + carrier(spin_system, '13C', 'comm')
    test_close(
        'carrier all-spin selection',
        C_all,
        C_ref,
        1e-8,
        1e-14,
        'carrier() all-spin mode must sum the isotope-specific carriers',
    )

    # Compare the proton carrier against the corresponding Lz operator
    # DIV: c38aa4805c0b36f4218651
    C_ref = basefrqs[0] * operator(spin_system, ['Lz'], [0], 'comm')
    test_close(
        'carrier proton frequency',
        C_comm,
        C_ref,
        1e-8,
        1e-14,
        'carrier() must scale Lz by the free-particle Larmor frequency',
    )


def local_test_frqoffset():
    """Check single-channel and duplicate-channel frequency offsets."""

    # Build the offset test system and start from a zero Hamiltonian
    spin_system = local_sphten_system()
    H0 = sps.csc_matrix((spin_system['bas']['basis'].shape[0], spin_system['bas']['basis'].shape[0]))

    # Apply independent offsets to both isotopes
    # DIV: 384dd5ee97aa2e128e4700
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H', '13C']
    parameters['offset'] = [25.0, -40.0]
    H_obs = frqoffset(spin_system, H0, parameters)
    H_ref = 2 * np.pi * 25.0 * operator(spin_system, 'Lz', '1H') - 2 * np.pi * 40.0 * operator(spin_system, 'Lz', '13C')
    test_close(
        'frequency offset independent channels',
        H_obs,
        H_ref,
        1e-12,
        1e-12,
        'frqoffset() must add one Lz term per independent channel',
    )

    # Apply duplicated proton channels carrying the same offset
    parameters['spins'] = ['1H', '13C', '1H']
    parameters['offset'] = [25.0, -40.0, 25.0]
    H_obs = frqoffset(spin_system, H0, parameters)
    test_close(
        'frequency offset duplicate channels',
        H_obs,
        H_ref,
        1e-12,
        1e-12,
        'frqoffset() must merge duplicate channel names with equal offsets',
    )


def local_test_rotframe():
    """Check the zeroth-order rotating-frame transformation."""

    # Build a one-spin Hilbert-space laboratory-frame system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    spin_system = assume(spin_system, 'labframe')

    # Form a carrier plus a small transverse perturbation
    H0 = carrier(spin_system, '1H')
    H1 = 1e3 * operator(spin_system, 'Lx', '1H')
    H1 = (H1 + H1.conj().T) / 2

    # Zeroth-order rotating-frame theory must remove only the carrier
    Hr = rotframe(spin_system, H0, H0 + H1, '1H', 0)
    test_close(
        'rotframe zeroth-order perturbation',
        Hr,
        H1,
        1e-10,
        1e-14,
        'rotframe() at order zero must return the laboratory-frame perturbation H-H0',
    )


def local_test_average():
    """Check average-Hamiltonian and Krylov-Bogolyubov branches."""

    # Build a quiet spin system for averaging diagnostics
    spin_system = local_sphten_system()

    # Define an unmodulated two-level Hamiltonian decomposition
    # DIV: ed870b7edec51a41eb347b
    Hp = sps.csc_matrix((2, 2))
    H0 = sps.csc_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    Hm = sps.csc_matrix((2, 2))
    omega = 2 * np.pi * 1000
    theories = [
        'ah_first_order',
        'ah_second_order',
        'ah_third_order',
        'kb_first_order',
        'kb_second_order',
        'kb_third_order',
        'matrix_log',
    ]

    # Check every advertised averaging branch in the unmodulated limit
    for n in range(len(theories)):
        H_obs = average(spin_system, Hp, H0, Hm, omega, theories[n])
        test_close(
            'average unmodulated ' + theories[n],
            H_obs,
            H0,
            1e-10,
            1e-12,
            'average() must leave an unmodulated Hamiltonian unchanged',
        )


def local_test_orientation():
    """Check explicit non-zero-angle rotational-basis contraction."""

    # Build a sparse rank-one and rank-two rotational basis by hand
    # DIV: 3125cd042ef45aa1773b50
    Q = [
        [[sps.csc_matrix((2, 2)) for _ in range(3)] for _ in range(3)],
        [[sps.csc_matrix((2, 2)) for _ in range(5)] for _ in range(5)],
    ]
    Q[0][0][2] = sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    Q[0][2][0] = sps.csc_matrix(np.array([[0.0, 0.0], [1.0, 0.0]]))
    Q[1][2][2] = sps.csc_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))

    # Contract the basis at a non-trivial orientation
    # DIV: cb59f04d07096650146996
    angles = np.array([0.2, 0.3, -0.4])
    H_obs = orientation(Q, angles)
    D1 = wigner(1, angles[0], angles[1], angles[2])
    D2 = wigner(2, angles[0], angles[1], angles[2])
    H_ref = D1[0, 2] * Q[0][0][2] + D1[2, 0] * Q[0][2][0] + D2[2, 2] * Q[1][2][2]
    H_ref = (H_ref + H_ref.conj().T) / 2

    # Check the non-zero-angle sparse contraction
    test_close(
        'non-zero Euler orientation',
        H_obs,
        H_ref,
        1e-14,
        1e-14,
        'orientation() must contract populated Wigner components at non-zero Euler angles',
    )


def local_sphten_system():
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
