"""
Euler angle superposition tests.

Translated from euler_sup_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm

from spintropy import euler2dcm, euler_sup


def euler_sup_test():
    """Euler angle superposition test."""

    # Identity composition test
    # DIV: 5308e8800e9c213e5875b5
    ang = euler_sup(np.zeros(3), np.zeros(3))
    if norm(euler2dcm(ang) - np.eye(3), 1) > 1e-12:
        raise RuntimeError('identity composition test failed.')

    # Random stress test
    for _ in range(2000):
        # Draw random Euler angles
        ang_one = 8 * np.pi * (np.random.rand(3) - 0.5)
        ang_two = 8 * np.pi * (np.random.rand(3) - 0.5)

        # Compose through Euler superposition utility
        ang_cmp = euler_sup(ang_one, ang_two)

        # Compose through direct matrix multiplication
        dcm_ref = euler2dcm(ang_two) @ euler2dcm(ang_one)

        # Compare the two composite matrices
        if norm(euler2dcm(ang_cmp) - dcm_ref, 1) > 1e-3:
            raise RuntimeError('random stress test failed.')

    # Singular branch stress test A
    for _ in range(500):
        # Draw random near-singular rotations
        ang_one = np.array(
            [
                8 * np.pi * (np.random.rand() - 0.5),
                1e-12 * np.random.randn(),
                8 * np.pi * (np.random.rand() - 0.5),
            ]
        )
        ang_two = np.array(
            [
                8 * np.pi * (np.random.rand() - 0.5),
                1e-12 * np.random.randn(),
                8 * np.pi * (np.random.rand() - 0.5),
            ]
        )

        # Compose through Euler superposition utility
        ang_cmp = euler_sup(ang_one, ang_two)

        # Compose through direct matrix multiplication
        dcm_ref = euler2dcm(ang_two) @ euler2dcm(ang_one)

        # Compare the two composite matrices
        if norm(euler2dcm(ang_cmp) - dcm_ref, 1) > 1e-3:
            raise RuntimeError('singular beta~0 stress test failed.')

    # Singular branch stress test B
    for _ in range(500):
        # Draw random near-singular rotations
        ang_one = np.array(
            [
                8 * np.pi * (np.random.rand() - 0.5),
                np.pi + 1e-12 * np.random.randn(),
                8 * np.pi * (np.random.rand() - 0.5),
            ]
        )
        ang_two = np.array(
            [
                8 * np.pi * (np.random.rand() - 0.5),
                np.pi + 1e-12 * np.random.randn(),
                8 * np.pi * (np.random.rand() - 0.5),
            ]
        )

        # Compose through Euler superposition utility
        ang_cmp = euler_sup(ang_one, ang_two)

        # Compose through direct matrix multiplication
        dcm_ref = euler2dcm(ang_two) @ euler2dcm(ang_one)

        # Compare the two composite matrices
        if norm(euler2dcm(ang_cmp) - dcm_ref, 1) > 1e-3:
            raise RuntimeError('singular beta~pi stress test failed.')

    # Singular branch stress test C
    for _ in range(500):
        # Draw same-phase rotations adding to beta=pi
        alp = 2 * np.pi * (np.random.rand() - 0.5)
        gam = 2 * np.pi * (np.random.rand() - 0.5)
        bet = np.pi * np.random.rand()
        ang_one = np.array([alp, bet, gam])
        ang_two = np.array([alp, np.pi - bet, gam])

        # Compose through Euler superposition utility
        ang_cmp = euler_sup(ang_one, ang_two)

        # Compose through direct matrix multiplication
        dcm_ref = euler2dcm(ang_two) @ euler2dcm(ang_one)

        # Compare the two composite matrices
        if norm(euler2dcm(ang_cmp) - dcm_ref, 1) > 1e-3:
            raise RuntimeError('mrsimulator singular branch test failed.')

    # Successful completion message
    print('Euler angle superposition test PASSED.')


if __name__ == '__main__':
    euler_sup_test()
