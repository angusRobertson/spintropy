"""
Tests waveform basis orthonormality. Syntax:

    test_wave_basis_orthonormality()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that sine, cosine, and Legendre waveform bases returned
by Spinach have orthonormal columns, as required by pulse optimisation.

Translated from test_wave_basis_orthonormality.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import wave_basis
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_wave_basis_orthonormality():
    """pulse waveform basis columns must be orthonormal."""

    # Check all supported basis families
    basis_types = ['sine_waves', 'cosine_waves', 'legendre']
    for n in range(len(basis_types)):
        # Build a small waveform basis
        B = wave_basis(basis_types[n], 5, 32)

        # Check orthonormality of columns
        test_close(
            basis_types[n] + ' Gram matrix',
            B.conj().T @ B,
            np.eye(5),
            1e-12,
            1e-12,
            'orthonormal columns give independent waveform coefficients',
        )
