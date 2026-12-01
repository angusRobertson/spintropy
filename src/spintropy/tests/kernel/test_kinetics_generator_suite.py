"""
Tests kinetics and flow generator helpers. Syntax:

    test_kinetics_generator_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks linear equilibrium, chemical reaction generators, full
chemical kinetics generators, and a minimal hydrodynamic diffusion
generator against conservation and detailed-balance invariants.

Translated from test_kinetics_generator_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import equilibrate, flow_gen, kinetics, react_gen
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_kinetics_generator_suite():
    """kinetic generators must conserve matter and equilibrate closed systems correctly."""

    # A two-state reversible Markov generator has a closed equilibrium ratio
    K = np.array([[-2.0, 1.0], [2.0, -1.0]])
    c0 = np.array([[3.0], [0.0]])
    ceq = equilibrate(K, c0)
    test_close(
        'equilibrate two-state detailed balance',
        ceq,
        np.array([[1.0], [2.0]]),
        1e-14,
        1e-14,
        'at equilibrium k_21*c_1=k_12*c_2 while total concentration is conserved',
    )
    test_close(
        'equilibrate zero shortcut',
        equilibrate(K, np.array([[0.0], [0.0]])),
        np.array([[0.0], [0.0]]),
        0,
        0,
        'zero initial concentration remains zero',
    )

    # Build a two-site exchange Spinach system used by react_gen and kinetics
    # DIV: 6007f2e239fb42c2b74ad2
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['chem'] = {}
    inter['chem']['parts'] = [[0], [1]]
    inter['chem']['rates'] = np.array([[-1, 1], [1, -1]], dtype=float)
    inter['chem']['concs'] = [1, 1]
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # react_gen must build a conservative drain/fill mapping for a specified reaction
    # DIV: cae013a86b45ff491ee5b5
    reaction = {}
    reaction['reactants'] = 0
    reaction['products'] = 1
    reaction['matching'] = np.array([[0, 1]])
    G = react_gen(spin_system, reaction)
    test_close(
        'react_gen one reaction count',
        len(G),
        1,
        0,
        0,
        'one reactant channel produces one reaction-generator matrix',
    )

    # Sum each generator column and compare against a same-shaped zero row
    # DIV: b923165ea783939ca4b307
    react_col_sums = np.sum(G[0].toarray(), axis=0)
    test_close(
        'react_gen conservation',
        react_col_sums,
        np.zeros(G[0].shape[1]),
        1e-14,
        1e-14,
        'reaction drain and fill terms conserve total population column by column',
    )

    # Full kinetics generator for symmetric exchange must conserve population
    Kspin = kinetics(spin_system)
    kinetics_col_sums = np.sum(Kspin.toarray(), axis=0)
    test_close(
        'kinetics column sums',
        kinetics_col_sums,
        np.zeros(Kspin.shape[1]),
        1e-14,
        1e-14,
        'closed chemical kinetics generator has zero column sums',
    )

    # A minimal two-cell diffusion mesh must produce a conservative symmetric generator
    # DIV: 43e5c8dd2e9be2f5be6936
    mesh: dict[str, Any] = {}
    mesh['vor'] = {}
    mesh['vor']['ncells'] = 2
    mesh['vor']['weights'] = np.array([1.0, 1.0])
    mesh['vor']['vertices'] = np.array([[0.0, 0.0], [0.0, 1.0]])
    mesh['vor']['cells'] = [[0, 1], [0, 1]]
    mesh['idx'] = {}
    mesh['idx']['active'] = np.array([0, 1])
    mesh['idx']['triangles'] = np.array([[0, 1, 2]])
    mesh['x'] = np.array([0.0, 1.0, 0.0])
    mesh['y'] = np.array([0.0, 0.0, 1.0])
    mesh['u'] = np.array([0.0, 0.0, 0.0])
    mesh['v'] = np.array([0.0, 0.0, 0.0])
    flow_system = {}
    flow_system['sys'] = {'output': 'hush'}
    flow_system['mesh'] = mesh
    F = flow_gen(flow_system, {'diff': 0.5})
    test_close(
        'flow_gen minimal diffusion',
        F,
        np.array([[-0.5, 0.5], [0.5, -0.5]]),
        1e-14,
        1e-14,
        'two identical cells sharing a unit boundary with D=0.5 give a symmetric conservative diffusion generator',
    )
    test_close(
        'flow_gen column sums',
        np.sum(F.toarray(), axis=0),
        np.array([0.0, 0.0]),
        1e-14,
        1e-14,
        'hydrodynamic flow/diffusion generator conserves total population',
    )
