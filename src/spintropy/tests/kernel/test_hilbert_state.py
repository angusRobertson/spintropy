"""
Tests Hilbert-space state generation. Syntax:

    test_hilbert_state()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that state() returns the expected density matrices in
Hilbert space for a one-spin system.

Translated from test_hilbert_state.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import pauli, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_hilbert_state():
    """state() must map observable labels to density matrices."""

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

    # Check density matrices generated from state labels
    # DIV: 4252e3798e277b822baabc
    test_close(
        'Lz state',
        state(spin_system, 'Lz', 0),
        S['z'],
        1e-15,
        1e-15,
        'the Lz state is the longitudinal magnetisation density matrix',
    )
    test_close(
        'Lx state',
        state(spin_system, 'Lx', 0),
        S['x'],
        1e-15,
        1e-15,
        'the Lx state is the transverse in-phase density matrix',
    )
    test_close(
        'identity state',
        state(spin_system, 'E', 0),
        S['u'],
        1e-15,
        1e-15,
        'the E state is the unit density matrix',
    )
