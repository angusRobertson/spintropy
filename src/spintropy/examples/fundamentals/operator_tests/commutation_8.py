"""
Delicate action and commutation tests for Hilbert-Liouville
conversion and Stevens operators.

Translated from commutation_8.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import hilb2liouv, pauli, spinach_capture, stevens


def commutation_8():
    """Vectorisation identities for Hilbert-Liouville conversion and first-rank Stevens operators."""

    # Accuracy threshold
    tol = 1e-10

    # Test Hilbert-Liouville conversion identities
    dim = 6
    h = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    r = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    l_left = hilb2liouv(h, 'left')
    l_right = hilb2liouv(h, 'right')
    l_comm = hilb2liouv(h, 'comm')
    l_acomm = hilb2liouv(h, 'acomm')
    r_vec = hilb2liouv(r, 'statevec')

    # Build Hilbert-space products for vectorization checks
    hr = h @ r
    rh = r @ h

    # Compare left, right, commutator and anticommutator actions
    # DIV: bae2712c3dd4621b4795e1
    err_left = np.linalg.norm(l_left @ r_vec - hr.flatten(order='F'), 2)
    err_right = np.linalg.norm(l_right @ r_vec - rh.flatten(order='F'), 2)
    err_comm = np.linalg.norm(l_comm @ r_vec - (hr - rh).flatten(order='F'), 2)
    err_acomm = np.linalg.norm(l_acomm @ r_vec - (hr + rh).flatten(order='F'), 2)

    # Report Hilbert-Liouville conversion failures
    # DIV: 1dc7df6d4d7c37d6684868
    if np.nanmax([err_left, err_right, err_comm, err_acomm]) > tol:
        raise RuntimeError('Hilbert-Liouville conversion test FAILED.')

    print('Hilbert-Liouville conversion test PASSED.')

    # Test first-rank Stevens operators against Pauli operators
    for mult in [2, 3, 5, 8]:
        # Build Stevens and Pauli operators
        big_l = pauli(mult)
        o_10 = stevens(mult, 1, 0)
        o_11 = stevens(mult, 1, 1)
        o_1m1 = stevens(mult, 1, -1)

        # Compare first-rank operators
        # DIV: dda636224c0caee979134b
        err_z = spnorm(o_10 - big_l['z'], 'fro')
        err_x = spnorm(o_11 - big_l['x'], 'fro')
        err_y = spnorm(o_1m1 - big_l['y'], 'fro')

        # Report first-rank Stevens failures
        # DIV: ae0d80db26fbca50e27828
        if np.nanmax([err_z, err_x, err_y]) > tol:
            raise RuntimeError('Stevens first-rank mapping test FAILED.')

    print('Stevens first-rank mapping test PASSED.')

    # The first-rank Stevens operators of the last pass, under the names the comparison joins on
    # DIV: e71c9101072fbc76e62161
    O_10 = o_10
    O_11 = o_11
    O_1m1 = o_1m1

    spinach_capture(O_10=O_10, O_11=O_11, O_1m1=O_1m1)


if __name__ == '__main__':
    commutation_8()
