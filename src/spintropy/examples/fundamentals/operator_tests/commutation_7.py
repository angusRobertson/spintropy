"""
Expansion relations for operator basis transforms.

Translated from commutation_7.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    bos2ist,
    boson_mono,
    enlev2bm,
    enlev2ist,
    hdot,
    irr_sph_ten,
    oper2bm,
    sin_tran,
    spinach_capture,
    weyl,
)


def commutation_7():
    """Round-trip tests of the IST, bosonic monomial and single-transition expansions."""

    # Accuracy threshold
    tol = 1e-10

    # Test IST expansion of Zeeman level projectors
    mult = 5
    ist = irr_sph_ten(mult)
    for lvl_num in range(1, mult + 1):
        # Build known Zeeman projector
        p = np.zeros((mult, mult))
        p[mult - lvl_num, mult - lvl_num] = 1

        # Obtain IST expansion.
        # DIV: 33087f4a93ac54389b52c1
        states, coeffs = enlev2ist(mult, lvl_num, 'S')

        # Reconstruct operator from IST terms
        p_rec = np.zeros((mult, mult), dtype=complex)
        for n in range(states.size):
            p_rec = p_rec + coeffs[n] * ist[states[n]].toarray()

        # Report IST expansion failures
        if np.linalg.norm(p - p_rec, 'fro') > tol:
            raise RuntimeError('Zeeman projector IST expansion test FAILED.')

    print('Zeeman projector IST expansion test PASSED.')

    # Test BM expansion of bosonic level projectors
    nlevels = 6
    bm = boson_mono(nlevels)
    for lvl_num in range(1, nlevels + 1):
        # Build known bosonic projector
        p = np.zeros((nlevels, nlevels))
        p[lvl_num - 1, lvl_num - 1] = 1

        # Obtain BM expansion.
        states, coeffs = enlev2bm(nlevels, lvl_num)

        # Reconstruct operator from BM terms
        p_rec = np.zeros((nlevels, nlevels), dtype=complex)
        for n in range(states.size):
            p_rec = p_rec + coeffs[n] * bm[states[n]].toarray()

        # Report BM expansion failures
        if np.linalg.norm(p - p_rec, 'fro') > tol:
            raise RuntimeError('Bosonic projector BM expansion test FAILED.')

    print('Bosonic projector BM expansion test PASSED.')

    # Test bosonic product to IST conversion
    w = weyl(nlevels)
    ist_bos = irr_sph_ten(nlevels)
    prod_list = ['CA', 'ACCA', 'CCAAA']
    for prod_spec in prod_list:
        # Build operator product explicitly
        p_prod = sps.eye(nlevels, nlevels, format='csc')
        for k in range(len(prod_spec)):
            if prod_spec[k] == 'C':
                p_prod = p_prod @ w['c']
            else:
                p_prod = p_prod @ w['a']

        # Obtain IST expansion
        states, coeffs = bos2ist(prod_spec, nlevels)

        # Reconstruct operator from IST terms
        p_rec = np.zeros((nlevels, nlevels), dtype=complex)
        for k in range(states.size):
            p_rec = p_rec + coeffs[k] * ist_bos[states[k]].toarray()

        # Report bosonic IST conversion failures
        # DIV: eb50fefc697edf83b8b592
        if np.linalg.norm(p_prod.toarray() - p_rec, 'fro') > tol:
            raise RuntimeError('Bosonic operator IST conversion test FAILED.')

    print('Bosonic operator IST conversion test PASSED.')

    # Test matrix expansion into single-transition basis
    dim = 7
    a = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    sin_ops = sin_tran(dim)
    a_rec = np.zeros((dim, dim), dtype=complex)
    for n in range(len(sin_ops)):
        # Add transition basis term
        a_rec = a_rec + hdot(sin_ops[n], a) * sin_ops[n].toarray()

    # Report single-transition expansion failures
    if np.linalg.norm(a - a_rec, 'fro') > tol:
        raise RuntimeError('Single transition basis expansion test FAILED.')

    print('Single transition basis expansion test PASSED.')

    # Test BM basis expansion of a random bosonic operator
    a = np.random.randn(nlevels, nlevels) + 1j * np.random.randn(nlevels, nlevels)
    states, coeffs = oper2bm(a)
    a_rec = np.zeros((nlevels, nlevels), dtype=complex)
    for n in range(states.size):
        # Add BM basis term
        a_rec = a_rec + coeffs[n] * bm[states[n]].toarray()

    # Report BM expansion failures
    if np.linalg.norm(a - a_rec, 'fro') / np.linalg.norm(a, 'fro') > 1e-8:
        raise RuntimeError('Bosonic monomial expansion test FAILED.')

    print('Bosonic monomial expansion test PASSED.')

    # The last bosonic product and its IST reconstruction, under the names the comparison joins on
    # DIV: 3f7d9a54d1db9e1ac1ade7
    P = p_prod
    P_rec = p_rec

    spinach_capture(P=P, P_rec=P_rec)


if __name__ == '__main__':
    commutation_7()
