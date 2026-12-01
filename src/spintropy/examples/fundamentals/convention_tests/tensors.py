"""
Test the conversion from Stevens operator coefficients to
irreducible spherical tensor coefficients.

Translated from tensors.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import norm

from spintropy import stevens, irr_sph_ten, stev2sph


def tensors():
    """Stevens to IST coefficient conversion test."""

    # Test up to rank 6 on spin 15/2
    max_rank = 6
    mult = 16

    # Generate a random set of Stevens operator coefficients
    r = {}
    for k in range(1, max_rank + 1):
        r[k] = np.random.rand(2 * k + 1) - 0.5

    # Build the linear combination
    lin_comb_a = sparse.csr_matrix((mult, mult), dtype=complex)
    for k in range(1, max_rank + 1):
        for q in range(2 * k + 1):
            lin_comb_a = lin_comb_a + r[k][q] * stevens(mult, k, q - k)

    # Translate the coefficients into ISTs
    for k in range(1, max_rank + 1):
        r[k] = stev2sph(k, r[k])

    # Build the linear combination
    lin_comb_b = sparse.csr_matrix((mult, mult), dtype=complex)
    for k in range(1, max_rank + 1):
        T = irr_sph_ten(mult, k)
        for q in range(2 * k + 1):
            lin_comb_b = lin_comb_b + r[k][q] * T[q]

    # Subtract the matrices and check the norm
    if norm(lin_comb_b - lin_comb_a, 1) < 1e-6:
        print('Test passed.')
    else:
        print('Test FAILED.')
        print(lin_comb_a.toarray())
        print(lin_comb_b.toarray())
        raise RuntimeError('tensor conversion test FAILED.')


if __name__ == '__main__':
    tensors()
