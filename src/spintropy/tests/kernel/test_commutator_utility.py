"""
Tests the commutator utility. Syntax:

    test_commutator_utility()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that comm(A,B) implements AB-BA and returns zero for
mutually commuting matrices.

Translated from test_commutator_utility.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import comm
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_commutator_utility():
    """comm(A,B) must return AB-BA exactly."""

    # Define a non-commuting pair and its reference commutator
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[0, 1], [-1, 2]])
    C = A @ B - B @ A

    # Check the utility on a non-commuting pair
    test_close('non-commuting pair', comm(A, B), C, 1e-15, 1e-15, 'the commutator is defined as AB-BA')

    # Check a commuting diagonal pair
    D = np.diag([1, 2, 3])
    E = np.diag([4, 5, 6])
    test_close(
        'commuting diagonal pair',
        comm(D, E),
        np.zeros((3, 3)),
        1e-15,
        1e-15,
        'diagonal matrices in the same basis commute',
    )
