"""
Tests Hilbert-space operator generation. Syntax:

    test_hilbert_operator()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that operator() builds the correct one-spin Hilbert-space
angular momentum matrices from human-readable labels.

Translated from test_hilbert_operator.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import operator, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_hilbert_operator():
    """operator() must map Lx, Ly, Lz, L+, and L- labels to spin matrices."""

    # Build a one-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Textbook spin-half reference matrices
    S = pauli(2)

    # Check label-to-matrix mapping
    # DIV: 4c43210f72dbc9aac5cda2
    test_close(
        'Lx operator',
        operator(spin_system, 'Lx', 0),
        S['x'],
        1e-15,
        1e-15,
        'a one-proton Lx operator is the spin-half Sx matrix',
    )
    test_close(
        'Ly operator',
        operator(spin_system, 'Ly', 0),
        S['y'],
        1e-15,
        1e-15,
        'a one-proton Ly operator is the spin-half Sy matrix',
    )
    test_close(
        'Lz operator',
        operator(spin_system, 'Lz', 0),
        S['z'],
        1e-15,
        1e-15,
        'a one-proton Lz operator is the spin-half Sz matrix',
    )
    test_close(
        'L+ operator',
        operator(spin_system, 'L+', 0),
        S['p'],
        1e-15,
        1e-15,
        'L+ is the spin raising operator in the Zeeman basis',
    )
    test_close(
        'L- operator',
        operator(spin_system, 'L-', 0),
        S['m'],
        1e-15,
        1e-15,
        'L- is the spin lowering operator in the Zeeman basis',
    )
