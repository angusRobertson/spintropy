"""
Tests angular-momentum coefficient and spherical-function helpers. Syntax:

    test_wigner_angular_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Clebsch-Gordan coefficients, Wigner symbols, Wigner D
matrices, and spherical harmonics against elementary exact values.

Translated from test_wigner_angular_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import clebsch_gordan, spher_harmon, wigner, wigner_3j, wigner_6j
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_wigner_angular_suite():
    """angular-momentum helpers must reproduce elementary exact quantum-mechanical coefficients."""

    # Coupling two spin-half particles gives triplet and singlet M=0 amplitudes of 1/sqrt(2)
    test_close(
        'clebsch_gordan triplet half-half',
        clebsch_gordan(1, 0, 1 / 2, 1 / 2, 1 / 2, -1 / 2),
        1 / np.sqrt(2),
        1e-14,
        1e-14,
        'the |1,0> triplet contains |alpha beta> with coefficient 1/sqrt(2)',
    )
    test_close(
        'clebsch_gordan singlet half-half',
        clebsch_gordan(0, 0, 1 / 2, 1 / 2, 1 / 2, -1 / 2),
        1 / np.sqrt(2),
        1e-14,
        1e-14,
        'the |0,0> singlet contains |alpha beta> with coefficient 1/sqrt(2) in Spinach phase convention',
    )
    test_close(
        'clebsch_gordan forbidden projection',
        clebsch_gordan(1, 1, 1 / 2, 1 / 2, 1 / 2, -1 / 2),
        0,
        1e-14,
        1e-14,
        'forbidden projection combinations return zero',
    )

    # Wigner 3j values follow from the relation to Clebsch-Gordan coefficients
    test_close(
        'wigner_3j 1 1 0',
        wigner_3j(1, 0, 1, 0, 0, 0),
        -1 / np.sqrt(3),
        1e-14,
        1e-14,
        'the elementary (1 1 0; 0 0 0) Wigner 3j symbol is -1/sqrt(3)',
    )
    test_close(
        'wigner_6j all zero',
        wigner_6j(0, 0, 0, 0, 0, 0),
        1,
        1e-14,
        1e-14,
        'the all-zero Wigner 6j symbol is unity',
    )
    test_close(
        'wigner_6j all ones',
        wigner_6j(1, 1, 1, 1, 1, 1),
        1 / 6,
        1e-14,
        1e-14,
        'the Wigner 6j symbol with all angular momenta one is 1/6',
    )

    # Wigner D matrices are unitary representations and reduce to identity for zero rotation
    D1 = wigner(1, 0, np.pi / 2, 0)
    D1_ref = np.array(
        [[1 / 2, -1 / np.sqrt(2), 1 / 2], [1 / np.sqrt(2), 0, -1 / np.sqrt(2)], [1 / 2, 1 / np.sqrt(2), 1 / 2]]
    )
    test_close(
        'wigner rank one beta pi/2',
        D1,
        D1_ref,
        1e-14,
        1e-14,
        'the rank-one Wigner matrix at beta=pi/2 has the Brink-Satchler closed form',
    )
    D0 = wigner(2, 0, 0, 0)
    D = wigner(2, 0.2, 0.4, 0.7)
    test_close(
        'wigner identity rotation',
        D0,
        np.eye(5),
        1e-14,
        1e-14,
        'zero Euler angles give the identity Wigner D matrix',
    )
    test_close(
        'wigner unitarity',
        D.conj().T @ D,
        np.eye(5),
        1e-13,
        1e-13,
        'Wigner D matrices are unitary rotation representations',
    )

    # Spherical harmonics have elementary normalised values
    th = np.array([0, np.pi / 2, np.pi])
    ph = np.array([0, np.pi / 3, np.pi / 7])
    test_close(
        'spher_harmon Y00',
        spher_harmon(0, 0, th, ph),
        np.ones(th.shape) / np.sqrt(4 * np.pi),
        1e-14,
        1e-14,
        'Y_0^0 is the constant 1/sqrt(4*pi)',
    )
    test_close(
        'spher_harmon Y10',
        spher_harmon(1, 0, th, ph),
        np.sqrt(3 / (4 * np.pi)) * np.cos(th),
        1e-14,
        1e-14,
        'Y_1^0 is sqrt(3/(4*pi))*cos(theta)',
    )
