"""
Tests the internal consistency of kernel rotation functions.

Translated from rotations_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm

from spintropy import (
    euler2dcm,
    dcm2euler,
    dcm2wigner,
    mat2sphten,
    sphten2mat,
    anax2qter,
    qter2anax,
    anax2dcm,
    dcm2qter,
    qter2dcm,
    wigner,
)


def rotations_1():
    """Internal consistency tests for rotation functions."""

    # Generate a random symmetric traceless 3x3 matrix
    A = np.random.rand(3, 3)
    A = A + A.T
    A = A - np.trace(A) / 3

    # Generate a random set of Euler angles
    eulers = np.random.rand(3) * np.array([2 * np.pi, np.pi, 2 * np.pi])

    # == Test 1: euler2dcm, wigner, mat2sphten ==

    # DCM rotation followed by a transformation into irreducible components
    R = euler2dcm(eulers)
    _, _, rank2_a = mat2sphten(R @ A @ R.T)

    # Transformation into irreducible components followed by a Wigner rotation
    _, _, rank2 = mat2sphten(A)
    rank2_b = wigner(2, eulers[0], eulers[1], eulers[2]) @ rank2

    # Check the difference
    if norm(rank2_a - rank2_b, 2) < 1e-10:
        print('Test 1 passed.')
    else:
        raise RuntimeError('Test 1 inconsistency detected')

    # == Test 2: euler2dcm, dcm2euler ==

    # Transforms Euler angles into DCM
    R = euler2dcm(eulers)

    # Transform the DCM back into Euler angles
    new_eulers = dcm2euler(R)

    # Check the difference
    if norm(eulers - new_eulers, 2) < 1e-3:
        print('Test 2 passed.')
    else:
        raise RuntimeError('Test 2 inconsistency detected')

    # == Test 3: euler2dcm, wigner, dcm2wigner ==

    # Transforms Euler angles into DCM, then DCM to Wigner matrix
    W_a = dcm2wigner(euler2dcm(eulers))

    # Transform Euler angles to Wigner matrix
    W_b = wigner(2, eulers[0], eulers[1], eulers[2])

    # Check the difference
    if norm(W_a - W_b, 2) < 1e-10:
        print('Test 3 passed.')
    else:
        raise RuntimeError('Test 3 inconsistency detected')

    # == Test 4: mat2sphten, sphten2mat ==

    # Transform the matrix into spherical tensors
    rank0, rank1, rank2 = mat2sphten(A)

    # Transform back
    B = sphten2mat(rank0, rank1, rank2)

    # Check the difference
    if norm(A - B, 2) < 1e-10:
        print('Test 4 passed.')
    else:
        raise RuntimeError('Test 4 inconsistency detected')

    # == Test 5: dcm2qter, qter2dcm ==

    # Generate a DCM
    R = euler2dcm(eulers)

    # Convert to a quaternion and back
    if norm(R - qter2dcm(dcm2qter(R)), 2) < 1e-10:
        print('Test 5 passed.')
    else:
        raise RuntimeError('Test 5 inconsistency detected')

    # == Test 6: anax2qter, qter2anax ==

    # Generate a unit quaternion
    q_vec = np.random.randn(4)
    q_vec = q_vec / norm(q_vec, 2)
    q1 = {'u': q_vec[0], 'i': q_vec[1], 'j': q_vec[2], 'k': q_vec[3]}

    # Convert to angle-axis and back
    aa_axis, aa_angle = qter2anax(q1)
    q2 = anax2qter(aa_axis, aa_angle)

    # Check the difference
    diff = norm([q1['u'] - q2['u'], q1['i'] - q2['i'], q1['j'] - q2['j'], q1['k'] - q2['k']], 2)
    if diff < 1e-10:
        print('Test 6 passed.')
    else:
        raise RuntimeError('Test 6 inconsistency detected')

    # == Test 7: qter2anax, anax2dcm, qter2dcm ==

    # Generate a unit quaternion
    q_vec = np.random.randn(4)
    q_vec = q_vec / norm(q_vec, 2)
    q = {'u': q_vec[0], 'i': q_vec[1], 'j': q_vec[2], 'k': q_vec[3]}

    # Convert directly to a DCM
    R1 = qter2dcm(q)

    # Convert to a DCM via angle-axis
    aa_axis, aa_angle = qter2anax(q)
    R2 = anax2dcm(aa_axis, aa_angle)

    # Check the difference
    if norm(R1 - R2, 2) < 1e-10:
        print('Test 7 passed.')
    else:
        raise RuntimeError('Test 7 inconsistency detected')


if __name__ == '__main__':
    rotations_1()
