"""
Tests cheap deterministic low-level utility functions. Syntax:

    test_lowlevel_utilities_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks small numerical helpers, matrix filters, integer type
selection, and analytic line-shape definitions against explicit answers.

Translated from test_lowlevel_utilities_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    atranspose,
    comm,
    frob_chop,
    gaussfun,
    hdot,
    keep_rank,
    killcross,
    killdiag,
    lorentzfun,
    min_int_type,
    remncomm,
    remtrace,
    rocomm,
    spden,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_lowlevel_utilities_suite():
    """cheap scalar and matrix helpers must preserve their documented algebraic definitions."""

    # Define small test matrices
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 1.0], [-1.0, 2.0]])

    # Check commutator and right-ordered nested commutator
    test_close('comm', comm(A, B), A @ B - B @ A, 1e-15, 1e-15, 'the commutator is AB-BA')
    test_close(
        'rocomm',
        rocomm([A, B, A]),
        comm(comm(A, B), A),
        1e-15,
        1e-15,
        'rocomm nests commutators from left to right over the supplied cell array',
    )

    # Check trace removal and commuting part extraction
    C = np.array([[2.0, 1.0], [0.0, 4.0]])
    test_close(
        'remtrace',
        remtrace(C),
        np.array([[-1.0, 1.0], [0.0, 1.0]]),
        1e-15,
        1e-15,
        'remtrace subtracts trace(A)/dim times the unit matrix',
    )
    # DIV: 49f294a150bdafb078092b
    H = np.array([[2.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
    test_close(
        'remncomm diagonal basis',
        remncomm(H, np.eye(2), np.array([1.0, 2.0])),
        np.diag(np.diag(H)),
        1e-15,
        1e-15,
        'in the eigenbasis of a non-degenerate B only the diagonal part commutes with B',
    )
    H = np.array([[2.0, 1.0 + 2j, 3.0], [1.0 - 2j, 5.0, 1j], [3.0, -1j, 1.0]])
    test_close(
        'remncomm degenerate basis',
        remncomm(H, np.eye(3), np.array([1.0, 1.0, 2.0])),
        np.array([[2.0, 1.0 + 2j, 0.0], [1.0 - 2j, 5.0, 0.0], [0.0, 0.0, 1.0]]),
        1e-15,
        1e-15,
        'in the eigenbasis of a degenerate B the whole degenerate block of A commutes with B',
    )
    H = np.array([[2.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
    test_close(
        'remncomm offset basis',
        remncomm(H, np.eye(2), np.array([1e12, 1e12 + 1])),
        np.diag(np.diag(H)),
        1e-15,
        1e-15,
        'eigenvalues of B that differ by one on a large common offset are not degenerate',
    )
    H = np.array([[2.0, 1.0 + 2j, 3.0], [1.0 - 2j, 5.0, 1j], [3.0, -1j, 1.0]])
    test_close(
        'remncomm wide spectrum',
        remncomm(H, np.eye(3), np.array([0.0, 1.0, 1e12])),
        np.diag(np.diag(H)),
        1e-15,
        1e-15,
        'a small splitting is not merged by a wide spectral span',
    )
    H = np.array([[2.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
    test_close(
        'remncomm shifted spectrum',
        remncomm(H, np.eye(2), np.array([1e12, 1e12 + 0.01])),
        np.diag(np.diag(H)),
        1e-15,
        1e-15,
        'the degeneracy criterion does not depend on the energy origin',
    )

    # Check Frobenius inner product and anti-diagonal transpose
    D = np.array([[1.0 + 1j, 2.0 - 1j], [3.0, 4j]])
    E = np.array([[2.0, 0.0], [1j, -3.0]])
    test_close(
        'hdot', hdot(D, E), np.trace(D.conj().T @ E), 1e-15, 1e-15, "hdot is the Frobenius inner product trace(A'B)"
    )
    test_close(
        'atranspose',
        atranspose(A),
        np.array([[4.0, 2.0], [3.0, 1.0]]),
        1e-15,
        1e-15,
        'atranspose reflects a matrix across the anti-diagonal',
    )

    # Check matrix wiping helpers
    # DIV: 7f8afed3275c0771b53c83
    M = np.arange(1.0, 17.0).reshape(4, 4, order='F')
    test_close(
        'killcross',
        killcross(M, [1, 3], [0, 2]),
        np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 10.0, 0.0], [0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 12.0, 0.0]]),
        1e-15,
        1e-15,
        'killcross zeroes the requested columns and rows',
    )
    test_close(
        'killdiag',
        killdiag(M, 1),
        np.array([[0.0, 5.0, 9.0, 13.0], [2.0, 0.0, 10.0, 14.0], [3.0, 7.0, 0.0, 15.0], [4.0, 8.0, 12.0, 0.0]]),
        1e-15,
        1e-15,
        'killdiag zeroes the requested diagonal brush band',
    )

    # Check rank and SVD truncation helpers
    S = np.diag([5.0, 2.0, 1.0])
    test_close(
        'keep_rank',
        keep_rank(S, 2),
        np.diag([5.0, 2.0, 0.0]),
        1e-14,
        1e-14,
        'keep_rank reconstructs a matrix from the requested leading singular values',
    )
    test_close(
        'frob_chop',
        frob_chop(np.array([5.0, 4.0, 0.3, 0.1]), 0.5),
        2,
        1e-15,
        1e-15,
        'frob_chop keeps the smallest rank whose discarded tail is below tolerance',
    )

    # Check analytic line shapes and spectral density at points with closed-form values
    x = np.array([0.0, 1.0])
    g_fwhm = 2 * np.sqrt(2 * np.log(2))
    test_close(
        'gaussfun',
        gaussfun(x, g_fwhm),
        np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
        1e-15,
        1e-15,
        'with sigma one, gaussfun is the standard normal density',
    )
    lor_r, lor_i = lorentzfun(0, 2 * np.pi, 2, x, 0)
    test_close(
        'lorentzfun real',
        lor_r,
        np.array([1.0, 1 / 2]),
        1e-15,
        1e-15,
        'zero-phase Lorentzian real part is 1/(1+x^2) for the chosen parameters',
    )
    test_close(
        'lorentzfun imaginary',
        lor_i,
        np.array([0.0, 1 / 2]),
        1e-15,
        1e-15,
        'zero-phase Lorentzian imaginary part is x/(1+x^2) for the chosen parameters',
    )
    test_close(
        'spden zero frequency',
        spden(2, 10, 0),
        1 / 300,
        1e-15,
        1e-15,
        'rank-two rotational spectral density at zero frequency is tau_c/(2L+1)',
    )
    test_close(
        'spden unit scaled frequency',
        spden(2, 10, 60),
        1 / 600,
        1e-15,
        1e-15,
        'when omega*tau_c is one, the Lorentzian spectral density is halved',
    )

    # Check minimum integer type selection at promotion boundaries
    test_true(
        'min_int_type signed int8',
        min_int_type(127, 'signed') == 'int8',
        '127 is representable in signed 8-bit storage',
    )
    test_true(
        'min_int_type signed int16',
        min_int_type(128, 'signed') == 'int16',
        '128 requires signed 16-bit storage',
    )
    test_true(
        'min_int_type unsigned uint8',
        min_int_type(255, 'unsigned') == 'uint8',
        '255 is representable in unsigned 8-bit storage',
    )
    test_true(
        'min_int_type unsigned uint16',
        min_int_type(256, 'unsigned') == 'uint16',
        '256 requires unsigned 16-bit storage',
    )
