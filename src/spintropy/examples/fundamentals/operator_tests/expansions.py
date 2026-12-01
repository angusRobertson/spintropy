"""
Product action tests for irreducible spherical tensor
operators and orthogonalised bosonic monomials.

Translated from expansions.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import bos_product_table, boson_ortho, irr_sph_ten, ist_product_table


def expansions():
    """Product action table tests for ISTs and orthogonalised bosonic monomials."""

    # Random level counts
    spin_mult = np.random.randint(2, 11)
    bos_nlevels = np.random.randint(3, 11)

    # Monomials and ISTs
    ist = irr_sph_ten(spin_mult)
    bos = boson_ortho(bos_nlevels)

    # Multiplication tables
    ist_ptl, ist_ptr = ist_product_table(spin_mult)
    bos_ptl, bos_ptr = bos_product_table(bos_nlevels)

    # Dense copies and Frobenius norms of the ISTs, hoisted out of the test loop
    # DIV: 2e223f261d227b45655b07
    ist_dense = [op.toarray() if sps.issparse(op) else np.asarray(op) for op in ist]
    ist_norms = [np.linalg.norm(op, 'fro') for op in ist_dense]

    # Dense copies and Frobenius norms of the monomials, hoisted the same way
    bos_dense = [op.toarray() if sps.issparse(op) else np.asarray(op) for op in bos]
    bos_norms = [np.linalg.norm(op, 'fro') for op in bos_dense]

    # IST test loop
    for n in range(len(ist)):
        for m in range(len(ist)):
            # Left side product action
            lspa_table = np.zeros((spin_mult, spin_mult))
            for k in range(len(ist)):
                lspa_table = lspa_table + ist_ptl[n, m, k] * ist_dense[k] / ist_norms[k]
            lspa_known = (ist_dense[n] @ ist_dense[m]) / ist_norms[m]

            # Right side product action
            rspa_table = np.zeros((spin_mult, spin_mult))
            for k in range(len(ist)):
                rspa_table = rspa_table + ist_ptr[n, m, k] * ist_dense[k] / ist_norms[k]
            rspa_known = (ist_dense[m] @ ist_dense[n]) / ist_norms[m]

            # Accuracy tests
            norm_diff_a = np.linalg.norm(lspa_table - lspa_known, 'fro')
            norm_diff_b = np.linalg.norm(rspa_table - rspa_known, 'fro')
            norm_scale = ist_norms[m]
            tol = np.sqrt(np.finfo(float).eps)
            if (norm_diff_a / norm_scale > tol) or (norm_diff_b / norm_scale > tol):
                raise RuntimeError('IST product action table test FAILED.')

    print('IST product action table test PASSED.')

    # BM test loop
    for n in range(len(bos)):
        for m in range(len(bos)):
            # Left side product action
            lspa_table = np.zeros((bos_nlevels, bos_nlevels))
            for k in range(len(bos)):
                lspa_table = lspa_table + bos_ptl[n, m, k] * bos_dense[k] / bos_norms[k]
            lspa_known = (bos_dense[n] @ bos_dense[m]) / bos_norms[m]

            # Right side product action
            rspa_table = np.zeros((bos_nlevels, bos_nlevels))
            for k in range(len(bos)):
                rspa_table = rspa_table + bos_ptr[n, m, k] * bos_dense[k] / bos_norms[k]
            rspa_known = (bos_dense[m] @ bos_dense[n]) / bos_norms[m]

            # Accuracy tests
            norm_diff_a = np.linalg.norm(lspa_table - lspa_known, 'fro')
            norm_diff_b = np.linalg.norm(rspa_table - rspa_known, 'fro')
            norm_scale = bos_norms[m]
            tol = np.sqrt(np.finfo(float).eps)
            if (norm_diff_a / norm_scale > tol) or (norm_diff_b / norm_scale > tol):
                raise RuntimeError('BM product action table test FAILED.')

    print('BM product action table test PASSED.')


if __name__ == '__main__':
    expansions()
