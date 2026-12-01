"""
Test of the span-skew interaction convention.

Translated from spsk_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm

from spintropy import euler2dcm, spsk2mat


def spsk_test():
    """Span-skew convention test."""

    # Eigenvalues
    xx = np.random.rand()
    yy = np.random.rand() + 3
    zz = np.random.rand() + 6

    # Euler angles
    alp = 2 * np.pi * np.random.rand()
    bet = np.pi * np.random.rand()
    gam = 2 * np.pi * np.random.rand()

    # Manual construction
    R = euler2dcm([alp, bet, gam])
    AM = R @ np.diag([xx, yy, zz]) @ R.T

    # Spinach construction
    iso = (xx + yy + zz) / 3
    sp = zz - xx
    sk = 3 * (yy - iso) / sp
    AS = spsk2mat(iso, sp, sk, alp, bet, gam)

    # Difference
    if norm(AM - AS, 1) < 1e-6:
        print('Test passed.')
    else:
        raise RuntimeError('Test FAILED.')


if __name__ == '__main__':
    spsk_test()
