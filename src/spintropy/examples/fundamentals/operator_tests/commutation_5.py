"""
Tests of basic product and commutation relations between
bosonic operators.

Translated from commutation_5.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import boson_mono, comm, lin2kq, weyl


def commutation_5():
    """Product and commutation relation tests for Weyl operators and bosonic monomials."""

    # Random dimension
    nlevels = 5 + np.random.randint(1, 21)

    # Accuracy threshold
    acc = 10 * nlevels * np.finfo(float).eps

    # Weyl operators
    weyl_ops = weyl(nlevels)

    # Product test
    # DIV: 03fd20c064f9cdcd9eefd9
    err = spnorm(weyl_ops['c'] @ weyl_ops['a'] - weyl_ops['n'], 'fro') / spnorm(weyl_ops['n'], 'fro')
    if err > acc:
        raise RuntimeError('Bosonic operator product test FAILED.')
    else:
        print('Bosonic operator product test PASSED.')

    # Exact commutator test
    err_a = spnorm(comm(weyl_ops['n'], weyl_ops['c']) - weyl_ops['c'], 'fro') / spnorm(weyl_ops['c'], 'fro')
    err_b = spnorm(comm(weyl_ops['n'], weyl_ops['a']) + weyl_ops['a'], 'fro') / spnorm(weyl_ops['a'], 'fro')
    if (err_a > acc) or (err_b > acc):
        raise RuntimeError('Bosonic operator commutation test 1 FAILED.')
    else:
        print('Bosonic operator commutation test 1 PASSED.')

    # Boundary commutator test
    # DIV: 83dc3833d3bdae116b5c4e
    comm_ac = comm(weyl_ops['a'], weyl_ops['c']).tolil()
    comm_ac[nlevels - 1, nlevels - 1] = 1
    comm_ac = comm_ac.tocsc()
    err = spnorm(comm_ac - weyl_ops['u'], 'fro') / spnorm(weyl_ops['u'], 'fro')
    if err > acc:
        raise RuntimeError('Bosonic operator commutation test 2 FAILED.')
    else:
        print('Bosonic operator commutation test 2 PASSED.')

    # Bosonic monomials
    monomials = boson_mono(nlevels)

    # Exact commutator test
    for n in range(len(monomials)):
        # Physical indices
        # DIV: 8e0bc664bba6ac06fa76d3
        k, q = lin2kq(nlevels, n + 1, 1)
        k = int(k)
        q = int(q)

        # Deviation norm testing
        err = spnorm(comm(weyl_ops['n'], monomials[n]) - (k - q) * monomials[n], 'fro') / spnorm(monomials[n], 'fro')
        if err > acc:
            raise RuntimeError('Bosonic operator commutation test 3 FAILED.')

    print('Bosonic operator commutation test 3 PASSED.')


if __name__ == '__main__':
    commutation_5()
