"""
Tests spin-one angular momentum matrices. Syntax:

    test_pauli_spin_one_algebra()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the spin-one representation: Sz projections are +1, 0,
and -1, ladder matrix elements are sqrt(2), and S^2=s(s+1)=2.

Translated from test_pauli_spin_one_algebra.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import comm, pauli
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_pauli_spin_one_algebra():
    """Spin-one operators must realise su(2), with S^2=2."""

    # Generate Spinach spin-one operators
    S = pauli(3)

    # Write the textbook spin-one matrices explicitly
    Sp = np.array([[0, np.sqrt(2), 0], [0, 0, np.sqrt(2)], [0, 0, 0]])
    Sm = Sp.conj().T
    Sz = np.diag([1, 0, -1])
    Sx = (Sp + Sm) / 2
    Sy = (Sp - Sm) / 2j

    # Check matrix elements and commutators
    test_close('Sz projections', S['z'], Sz, 1e-15, 1e-15, 'spin-one magnetic quantum numbers are +1, 0, and -1')
    test_close('S+ matrix elements', S['p'], Sp, 1e-15, 1e-15, 'ladder matrix elements are sqrt(s(s+1)-m(m+1))')
    test_close(
        'Sx from ladder operators', S['x'], Sx, 1e-15, 1e-15, 'Cartesian Sx is the Hermitian half-sum of S+ and S-'
    )
    test_close(
        'Sy from ladder operators',
        S['y'],
        Sy,
        1e-15,
        1e-15,
        'Cartesian Sy is the Hermitian half-difference divided by i',
    )
    test_close(
        '[Sx,Sy]=iSz',
        comm(S['x'], S['y']),
        1j * S['z'],
        1e-15,
        1e-15,
        'the spin-one matrices must obey the same su(2) algebra',
    )

    # Check the Casimir operator
    S2 = S['x'] @ S['x'] + S['y'] @ S['y'] + S['z'] @ S['z']
    test_close('S^2=s(s+1)', S2, 2 * S['u'], 1e-15, 1e-15, 'for s=1 the Casimir eigenvalue is 2')
