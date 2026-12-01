"""
Tests deterministic chemical kinetics helpers. Syntax:

    test_kinetics_invariants_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks closed-form steady states, independent reaction blocks,
reaction-generator state routing, and conservation in a tiny exchange
kinetics superoperator.

Translated from test_kinetics_invariants_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import equilibrate, kinetics, react_gen, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_kinetics_invariants_suite():
    """kinetic generators must conserve matter and route spin order between declared species."""

    # Check a two-site steady state from detailed balance
    kf = 2
    kr = 5
    K = np.array([[-kf, kr], [kf, -kr]], dtype=float)
    c0 = np.array([[2.0], [1.0]])
    ctot = np.sum(c0)
    c_ref = ctot * np.array([[kr], [kf]], dtype=float) / (kf + kr)
    test_close(
        'equilibrate two-site detailed balance',
        equilibrate(K, c0),
        c_ref,
        1e-13,
        1e-13,
        'at equilibrium k_forward c_1 equals k_reverse c_2 and total concentration is conserved',
    )

    # Check recursive treatment of independent reaction blocks
    K1 = np.array([[-1, 4], [1, -4]], dtype=float)
    K2 = np.array([[-3, 2], [3, -2]], dtype=float)
    K = sla.block_diag(K1, K2)
    c0 = np.array([[3.0], [0.0], [1.0], [2.0]])
    # DIV: 468c4358a67fd819f38748
    c_ref = np.vstack(
        [
            np.sum(c0[0:2]) * np.array([[4.0], [1.0]]) / 5,
            np.sum(c0[2:4]) * np.array([[2.0], [3.0]]) / 5,
        ]
    )
    test_close(
        'equilibrate independent blocks',
        equilibrate(K, c0),
        c_ref,
        1e-13,
        1e-13,
        'independent kinetic components equilibrate separately and retain their own material totals',
    )

    # Check the zero-concentration shortcut
    test_close(
        'equilibrate zero concentration',
        equilibrate(K, np.zeros((4, 1))),
        np.zeros((4, 1)),
        1e-15,
        1e-15,
        'a zero initial concentration vector remains zero for linear kinetics',
    )

    # Build a two-site spherical-tensor spin system for exchange and reactions
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['chem'] = {}
    # DIV: c32bf8dcb36870a42142b4
    inter['chem']['parts'] = [[0], [1]]
    inter['chem']['rates'] = np.array([[-3, 3], [3, -3]], dtype=float)
    inter['chem']['concs'] = [1, 1]
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Closed exchange must conserve every column sum of the kinetic generator
    K = kinetics(spin_system)
    # DIV: 44780bc62c3efb58001f5a
    col_sums = np.sum(K.toarray(), axis=0)
    test_close(
        'kinetics closed-exchange column sums',
        col_sums,
        np.zeros(col_sums.shape),
        1e-14,
        1e-14,
        'in a closed two-site exchange model all probability leaving a column re-enters elsewhere',
    )

    # A one-way reaction generator must drain source spin order and fill matched product spin order
    reaction = {}
    # DIV: 89e8aea31abe4539a90a99
    reaction['reactants'] = 0
    reaction['products'] = 1
    reaction['matching'] = np.array([[0, 1]])
    G = react_gen(spin_system, reaction)
    rho_source = state(spin_system, 'Lz', 0)
    rho_destin = state(spin_system, 'Lz', 1)
    test_close(
        'react_gen source-to-product routing',
        G[0] @ rho_source,
        rho_destin - rho_source,
        1e-14,
        1e-14,
        'a matched reactant spin order is removed from the source species and inserted into the product species',
    )
    test_close(
        'react_gen no action on product source',
        G[0] @ rho_destin,
        np.zeros(rho_destin.shape),
        1e-14,
        1e-14,
        'the reactant generator does not drain states already located on the product species',
    )
