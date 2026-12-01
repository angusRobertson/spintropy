"""
Tests of Spinach Stevens operator function against
explicit expressions from the literature.

Translated from stevens_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def norm(A, ord=None):
    """Norm that handles both sparse and dense matrices."""
    if sps.issparse(A):
        A = A.toarray()
    return np.linalg.norm(np.asarray(A), ord)


from spintropy import acomm, irr_sph_ten, pauli, spinach_capture, stevens


def stevens_test():
    """Stevens operator test against explicit literature expressions."""

    # Spin and multiplicity
    sqn = 12
    mult = 2 * sqn + 1

    # Spinach results, rank 6
    O_6_p6_Spinach = stevens(mult, 6, +6)
    O_6_p5_Spinach = stevens(mult, 6, +5)
    O_6_p4_Spinach = stevens(mult, 6, +4)
    O_6_p3_Spinach = stevens(mult, 6, +3)
    O_6_p2_Spinach = stevens(mult, 6, +2)
    O_6_p1_Spinach = stevens(mult, 6, +1)
    O_6_0_Spinach = stevens(mult, 6, 0)
    O_6_m1_Spinach = stevens(mult, 6, -1)
    O_6_m2_Spinach = stevens(mult, 6, -2)
    O_6_m3_Spinach = stevens(mult, 6, -3)
    O_6_m4_Spinach = stevens(mult, 6, -4)
    O_6_m5_Spinach = stevens(mult, 6, -5)
    O_6_m6_Spinach = stevens(mult, 6, -6)

    # Explicit formulae, rank 6
    S = pauli(mult)
    s = sqn * (sqn + 1)
    Sp = S['p']
    Sm = S['m']
    Sz = S['z']
    Su = S['u']

    O_6_p6_Stevens = (1 / 2) * (Sp**6 + Sm**6)
    O_6_p5_Stevens = (1 / 2) * acomm(Sz, Sp**5 + Sm**5) / 2
    O_6_p4_Stevens = (1 / 2) * acomm(11 * Sz**2 - (s + 38) * Su, Sp**4 + Sm**4) / 2
    O_6_p3_Stevens = (1 / 2) * acomm(11 * Sz**3 - (3 * s + 59) * Sz, Sp**3 + Sm**3) / 2
    O_6_p2_Stevens = (
        (1 / 2) * acomm(33 * Sz**4 - (18 * s + 123) * Sz**2 + (s**2 + 10 * s + 102) * Su, Sp**2 + Sm**2) / 2
    )
    O_6_p1_Stevens = (1 / 2) * acomm(33 * Sz**5 - (30 * s - 15) * Sz**3 + (5 * s**2 - 10 * s + 12) * Sz, Sp + Sm) / 2
    O_6_0_Stevens = (
        231 * Sz**6
        - (315 * s - 735) * Sz**4
        + (105 * s**2 - 525 * s + 294) * Sz**2
        - (5 * s**3 - 40 * s**2 + 60 * s) * Su
    )
    O_6_m1_Stevens = (1 / (2j)) * acomm(33 * Sz**5 - (30 * s - 15) * Sz**3 + (5 * s**2 - 10 * s + 12) * Sz, Sp - Sm) / 2
    O_6_m2_Stevens = (
        (1 / (2j)) * acomm(33 * Sz**4 - (18 * s + 123) * Sz**2 + (s**2 + 10 * s + 102) * Su, Sp**2 - Sm**2) / 2
    )
    O_6_m3_Stevens = (1 / (2j)) * acomm(11 * Sz**3 - (3 * s + 59) * Sz, Sp**3 - Sm**3) / 2
    O_6_m4_Stevens = (1 / (2j)) * acomm(11 * Sz**2 - (s + 38) * Su, Sp**4 - Sm**4) / 2
    O_6_m5_Stevens = (1 / (2j)) * acomm(Sz, Sp**5 - Sm**5) / 2
    O_6_m6_Stevens = (1 / (2j)) * (Sp**6 - Sm**6)

    # Differences, rank 6
    diffs = np.array(
        [
            norm(O_6_p6_Spinach - O_6_p6_Stevens, 1),
            norm(O_6_p5_Spinach - O_6_p5_Stevens, 1),
            norm(O_6_p4_Spinach - O_6_p4_Stevens, 1),
            norm(O_6_p3_Spinach - O_6_p3_Stevens, 1),
            norm(O_6_p2_Spinach - O_6_p2_Stevens, 1),
            norm(O_6_p1_Spinach - O_6_p1_Stevens, 1),
            norm(O_6_0_Spinach - O_6_0_Stevens, 1),
            norm(O_6_m1_Spinach - O_6_m1_Stevens, 1),
            norm(O_6_m2_Spinach - O_6_m2_Stevens, 1),
            norm(O_6_m3_Spinach - O_6_m3_Stevens, 1),
            norm(O_6_m4_Spinach - O_6_m4_Stevens, 1),
            norm(O_6_m5_Spinach - O_6_m5_Stevens, 1),
            norm(O_6_m6_Spinach - O_6_m6_Stevens, 1),
        ]
    )
    if norm(diffs) > 1e-4:
        raise RuntimeError('Stevens operator test FAILED.')

    # Spinach results, rank 4
    O_4_p4_Spinach = stevens(mult, 4, +4)
    O_4_p3_Spinach = stevens(mult, 4, +3)
    O_4_p2_Spinach = stevens(mult, 4, +2)
    O_4_p1_Spinach = stevens(mult, 4, +1)
    O_4_0_Spinach = stevens(mult, 4, 0)
    O_4_m1_Spinach = stevens(mult, 4, -1)
    O_4_m2_Spinach = stevens(mult, 4, -2)
    O_4_m3_Spinach = stevens(mult, 4, -3)
    O_4_m4_Spinach = stevens(mult, 4, -4)

    # Explicit formulae, rank 4
    S = pauli(mult)
    s = sqn * (sqn + 1)
    Sp = S['p']
    Sm = S['m']
    Sz = S['z']
    Su = S['u']

    O_4_p4_Stevens = (1 / 2) * (Sp**4 + Sm**4)
    O_4_p3_Stevens = (1 / 2) * acomm(Sz, Sp**3 + Sm**3) / 2
    O_4_p2_Stevens = (1 / 2) * acomm(7 * Sz**2 - (s + 5) * Su, Sp**2 + Sm**2) / 2
    O_4_p1_Stevens = (1 / 2) * acomm(7 * Sz**3 - (3 * s + 1) * Sz, Sp + Sm) / 2
    O_4_0_Stevens = 35 * Sz**4 - (30 * s - 25) * Sz**2 + (3 * s**2 - 6 * s) * Su
    O_4_m1_Stevens = (1 / (2j)) * acomm(7 * Sz**3 - (3 * s + 1) * Sz, Sp - Sm) / 2
    O_4_m2_Stevens = (1 / (2j)) * acomm(7 * Sz**2 - (s + 5) * Su, Sp**2 - Sm**2) / 2
    O_4_m3_Stevens = (1 / (2j)) * acomm(Sz, Sp**3 - Sm**3) / 2
    O_4_m4_Stevens = (1 / (2j)) * (Sp**4 - Sm**4)

    # Differences, rank 4
    diffs = np.array(
        [
            norm(O_4_p4_Spinach - O_4_p4_Stevens, 1),
            norm(O_4_p3_Spinach - O_4_p3_Stevens, 1),
            norm(O_4_p2_Spinach - O_4_p2_Stevens, 1),
            norm(O_4_p1_Spinach - O_4_p1_Stevens, 1),
            norm(O_4_0_Spinach - O_4_0_Stevens, 1),
            norm(O_4_m1_Spinach - O_4_m1_Stevens, 1),
            norm(O_4_m2_Spinach - O_4_m2_Stevens, 1),
            norm(O_4_m3_Spinach - O_4_m3_Stevens, 1),
            norm(O_4_m4_Spinach - O_4_m4_Stevens, 1),
        ]
    )
    if norm(diffs) > 1e-7:
        raise RuntimeError('Stevens operator test FAILED.')

    # Spinach results, rank 2
    O_2_p2_Spinach = stevens(mult, 2, +2)
    O_2_p1_Spinach = stevens(mult, 2, +1)
    O_2_0_Spinach = stevens(mult, 2, 0)
    O_2_m1_Spinach = stevens(mult, 2, -1)
    O_2_m2_Spinach = stevens(mult, 2, -2)

    # Explicit formulae, rank 2
    S = pauli(mult)
    s = sqn * (sqn + 1)
    Sp = S['p']
    Sm = S['m']
    Sz = S['z']
    Su = S['u']

    O_2_p2_Stevens = (1 / 2) * (Sp**2 + Sm**2)
    O_2_p1_Stevens = (1 / 2) * acomm(Sz, Sp + Sm) / 2
    O_2_0_Stevens = 3 * Sz**2 - s * Su
    O_2_m1_Stevens = (1 / (2j)) * acomm(Sz, Sp - Sm) / 2
    O_2_m2_Stevens = (1 / (2j)) * (Sp**2 - Sm**2)

    # Differences, rank 2
    diffs = np.array(
        [
            norm(O_2_p2_Spinach - O_2_p2_Stevens, 1),
            norm(O_2_p1_Spinach - O_2_p1_Stevens, 1),
            norm(O_2_0_Spinach - O_2_0_Stevens, 1),
            norm(O_2_m1_Spinach - O_2_m1_Stevens, 1),
            norm(O_2_m2_Spinach - O_2_m2_Stevens, 1),
        ]
    )
    if norm(diffs) > 1e-12:
        raise RuntimeError('Stevens operator test FAILED.')

    # IST formulae, rank 2
    T = irr_sph_ten(mult, 2)
    T2p2 = T[0]
    T2p1 = T[1]
    T20 = T[2]
    T2m1 = T[3]
    T2m2 = T[4]
    O_2_p2_IST = T2m2 + T2p2
    O_2_p1_IST = (T2m1 - T2p1) / 2
    O_2_0_IST = np.sqrt(6) * T20
    O_2_m1_IST = 1j * (T2m1 + T2p1) / 2
    O_2_m2_IST = 1j * (T2m2 - T2p2)

    # Differences, rank 2
    diffs = np.array(
        [
            norm(O_2_p2_Spinach - O_2_p2_IST, 1),
            norm(O_2_p1_Spinach - O_2_p1_IST, 1),
            norm(O_2_0_Spinach - O_2_0_IST, 1),
            norm(O_2_m1_Spinach - O_2_m1_IST, 1),
            norm(O_2_m2_Spinach - O_2_m2_IST, 1),
        ]
    )
    if norm(diffs) > 1e-10:
        raise RuntimeError('Stevens operator test FAILED.')

    # Report that the test is passed
    print('Stevens operator test PASSED.')

    spinach_capture(
        O_6_p6_Spinach=O_6_p6_Spinach,
        O_6_p5_Spinach=O_6_p5_Spinach,
        O_6_p4_Spinach=O_6_p4_Spinach,
        O_6_p3_Spinach=O_6_p3_Spinach,
        O_6_p2_Spinach=O_6_p2_Spinach,
        O_6_p1_Spinach=O_6_p1_Spinach,
        O_6_0_Spinach=O_6_0_Spinach,
        O_6_m1_Spinach=O_6_m1_Spinach,
        O_6_m2_Spinach=O_6_m2_Spinach,
        O_6_m3_Spinach=O_6_m3_Spinach,
        O_6_m4_Spinach=O_6_m4_Spinach,
        O_6_m5_Spinach=O_6_m5_Spinach,
        O_6_m6_Spinach=O_6_m6_Spinach,
        O_4_p4_Spinach=O_4_p4_Spinach,
        O_4_p3_Spinach=O_4_p3_Spinach,
        O_4_p2_Spinach=O_4_p2_Spinach,
        O_4_p1_Spinach=O_4_p1_Spinach,
        O_4_0_Spinach=O_4_0_Spinach,
        O_4_m1_Spinach=O_4_m1_Spinach,
        O_4_m2_Spinach=O_4_m2_Spinach,
        O_4_m3_Spinach=O_4_m3_Spinach,
        O_4_m4_Spinach=O_4_m4_Spinach,
        O_2_p2_Spinach=O_2_p2_Spinach,
        O_2_p1_Spinach=O_2_p1_Spinach,
        O_2_0_Spinach=O_2_0_Spinach,
        O_2_m1_Spinach=O_2_m1_Spinach,
        O_2_m2_Spinach=O_2_m2_Spinach,
    )


if __name__ == '__main__':
    stevens_test()
