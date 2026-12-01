"""
A sum across all elements of a cell array. Syntax:

    S = totsum(A)

Parameters:

    A - a list of numerical objects

Outputs:

    S - the sum of all elements in A

Notes: if all elements of A are sparse, a sparse result
       will be returned.

Translated from @cell/totsum.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/totsum.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def totsum(a: list[np.ndarray | sps.spmatrix]) -> np.ndarray | sps.spmatrix:
    """Sum all elements of a list of numeric matrices.

    If every element is sparse, the summation is performed by
    collecting COO data from all elements and building a
    single sparse matrix. Otherwise, dense addition is used.

    Parameters
    ----------
    a : list
        A list of numeric objects (np.ndarray or sparse matrices).

    Returns
    -------
    np.ndarray or sps.spmatrix
        The sum of all elements.
    """

    # Check consistency
    _grumble(a)

    # Check array type
    sparse_path = all(sps.issparse(elem) for elem in a)

    # Run the addition
    if sparse_path:
        # Run sparse matrix addition: collect COO triplets
        rows_list = []
        cols_list = []
        vals_list = []
        for elem in a:
            coo = sps.coo_matrix(elem)
            rows_list.append(coo.row)
            cols_list.append(coo.col)
            vals_list.append(coo.data)

        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        vals = np.concatenate(vals_list)

        # Build the sparse result (duplicate entries are summed)
        nrows, ncols = a[0].shape
        s = sps.coo_matrix((vals, (rows, cols)), shape=(nrows, ncols))
        s = s.tocsr()

    else:
        # Run full matrix addition, preserving the class of the input
        s = np.zeros(a[0].shape, dtype=a[0].dtype)
        for elem in a:
            s = s + elem

    return s


def _grumble(a: list[np.ndarray | sps.spmatrix]) -> None:
    """Consistency enforcement for totsum inputs."""

    if not isinstance(a, list):
        raise ValueError('A must be a cell array.')

    for elem in a:
        if not isinstance(elem, (np.ndarray, sps.spmatrix)):
            raise ValueError('all elements of A must be numeric.')
