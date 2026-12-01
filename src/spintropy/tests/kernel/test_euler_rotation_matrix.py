"""
Tests active ZYZ Euler rotation matrices. Syntax:

    test_euler_rotation_matrix()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the active convention used by Spinach: alpha=pi/2,
beta=0, gamma=0 is a counter-clockwise rotation around Z, taking x into y.

Translated from test_euler_rotation_matrix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import euler2dcm
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_euler_rotation_matrix():
    """euler2dcm must implement the active ZYZ convention."""

    # Build a simple ninety-degree Z rotation
    R = euler2dcm(np.pi / 2, 0, 0)
    R_ref = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    # Check the active rotation and orthogonality
    test_close('active Z rotation', R, R_ref, 1e-15, 1e-15, 'a positive active Z rotation maps the x axis into y')
    test_close('orthogonality', R.conj().T @ R, np.eye(3), 1e-15, 1e-15, 'proper rotations preserve vector lengths')
    test_close(
        'proper determinant', np.linalg.det(R), 1, 1e-15, 1e-15, 'direction cosine matrices must have determinant +1'
    )
    test_close(
        'vector action',
        R @ np.array([[1], [0], [0]]),
        np.array([[0], [1], [0]]),
        1e-15,
        1e-15,
        'the documented action is v=R*v for column vectors',
    )
