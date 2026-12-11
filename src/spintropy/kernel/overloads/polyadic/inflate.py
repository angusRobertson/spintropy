"""
Converts a polyadic representation of a matrix into a sparse mat-
rix. Syntax:

    answer = inflate(p)

The function opens up all the Kronecker products while preserving
the sparse type if some cores are sparse.

Parameters:

    p - a Polyadic object

Outputs:

    answer - a sparse matrix, except if prefixes or suffixes
             are full (in that case, a full matrix)

Translated from @polyadic/inflate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/inflate.m

"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Polyadic


def _ensure_sparse(m: np.ndarray | sps.spmatrix) -> sps.spmatrix:
    """Convert a matrix to sparse CSC, handling Opium and object-dtype arrays.

    When polyadic cores contain Opium objects they must be inflated to
    sparse matrices first.  When polyadic cores contain object-dtype
    numpy arrays (e.g. from mixed-type list construction), they must be
    cast to a numeric type before scipy.sparse can accept them.
    """
    # Opium objects have their own to_sparse() method
    from spintropy import Opium

    if isinstance(m, Opium):
        return m.to_sparse().tocsc()

    if sps.issparse(m):
        return m

    m = np.asarray(m)
    if m.dtype == object:
        # Attempt to cast to complex; this handles the common case
        # where object arrays contain numeric Python scalars
        m = m.astype(complex)
    return sps.csc_matrix(m)


def _get_shape(obj: np.ndarray | sps.spmatrix | complex) -> tuple[int, int]:
    """Row and column count of a core, a scalar counting as 1x1."""
    if len(getattr(obj, 'shape', ())) == 2:
        return obj.shape
    # Scalar
    return (1, 1)


def inflate(p: Polyadic | np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Convert a polyadic to a sparse matrix.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    scipy.sparse.spmatrix or np.ndarray
        Sparse matrix representation (or dense if prefixes/suffixes
        force it).
    """
    from spintropy import Opium, Polyadic

    # If p is already a plain matrix (not a Polyadic), return as sparse
    if not isinstance(p, Polyadic):
        if sps.issparse(p):
            return p
        return sps.csc_matrix(np.asarray(p))

    # Work on a copy of the lists so that the caller's object keeps its nested polyadics
    p = copy.copy(p)
    p.cores = [list(term) for term in p.cores]
    p.prefix = list(p.prefix)
    p.suffix = list(p.suffix)

    # Process nested polyadics in cores
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if callable(p.cores[n][k]):
                raise ValueError('function handle cores cannot be materialised.')
            if isinstance(p.cores[n][k], Polyadic):
                p.cores[n][k] = inflate(p.cores[n][k])
    for n in range(len(p.prefix)):
        if isinstance(p.prefix[n], Polyadic):
            p.prefix[n] = inflate(p.prefix[n])
    for n in range(len(p.suffix)):
        if isinstance(p.suffix[n], Polyadic):
            p.suffix[n] = inflate(p.suffix[n])

    # Find the core dimensions
    nrows = int(np.prod([_get_shape(core)[0] for core in p.cores[0]]))
    ncols = int(np.prod([_get_shape(core)[1] for core in p.cores[0]]))

    # Collect index arrays for all terms
    all_rows = []
    all_cols = []
    all_vals = []

    # Loop over the sum
    for n in range(len(p.cores)):
        # Compute the polyadic via Kronecker products
        term = p.cores[n][0]
        for k in range(1, len(p.cores[n])):
            term = sps.kron(_ensure_sparse(term), _ensure_sparse(p.cores[n][k]), format='coo')

        # Ensure term is a numeric sparse/dense matrix (handles Opium
        # objects and object-dtype arrays left from single-element cores)
        if not sps.issparse(term) and not isinstance(term, np.ndarray):
            term = _ensure_sparse(term)

        # Extract nonzero entries
        if sps.issparse(term):
            coo = sps.coo_matrix(term)
            all_rows.append(coo.row)
            all_cols.append(coo.col)
            all_vals.append(coo.data)
        else:
            # Dense term
            ii, jj = np.nonzero(term)
            all_rows.append(ii)
            all_cols.append(jj)
            all_vals.append(term[ii, jj])

    # Merge index arrays
    if len(all_vals) > 0 and any(len(v) > 0 for v in all_vals):
        rows = np.concatenate(all_rows)
        cols = np.concatenate(all_cols)
        vals = np.concatenate(all_vals)
        answer = sps.csc_matrix((vals, (rows, cols)), shape=(nrows, ncols))
    else:
        answer = sps.csc_matrix((nrows, ncols))

    # Multiply by prefixes (from innermost to outermost)
    for n in range(len(p.prefix) - 1, -1, -1):
        answer = p.prefix[n] @ answer

    # Multiply by suffixes
    for n in range(len(p.suffix)):
        answer = answer @ p.suffix[n]

    # Materialise a scaled identity produced by singleton affixes
    if isinstance(answer, Opium):
        answer = answer.to_sparse().tocsc()

    return answer
