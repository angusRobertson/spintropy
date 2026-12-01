"""
Tests removal of the isotropic tensor trace. Syntax:

    test_remtrace_tensor()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that remtrace subtracts the isotropic component of a
second-rank interaction tensor, leaving the anisotropic traceless part.

Translated from test_remtrace_tensor.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import remtrace
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_remtrace_tensor():
    """anisotropic interaction tensors are obtained by subtracting the isotropic trace."""

    # Define a symmetric interaction tensor with non-zero isotropic part
    A = np.array([[1, 2, 0], [2, 3, 0], [0, 0, 5]])
    A_ref = A - np.eye(3) * np.trace(A) / 3
    A_obs = remtrace(A)

    # Check explicit trace removal and invariants
    test_close(
        'explicit isotropic subtraction',
        A_obs,
        A_ref,
        1e-15,
        1e-15,
        'the isotropic part is trace(A)/3 times the unit matrix',
    )
    test_close('zero trace', np.trace(A_obs), 0, 1e-15, 1e-15, 'anisotropic second-rank tensors have zero trace')
    test_close(
        'anisotropy preserved',
        A_obs[0, 1],
        A[0, 1],
        1e-15,
        1e-15,
        'subtracting isotropic trace leaves off-diagonal anisotropy unchanged',
    )
