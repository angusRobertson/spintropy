"""
Sparse matrix unique-column utility. Syntax:

    A = spunicols(A)

Parameters:

    A   - sparse real double matrix

Outputs:

    A   - sparse real double matrix containing
          unique columns of the input matrix

Translated from spunicols.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spunicols.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def spunicols(A: sps.spmatrix) -> sps.csc_matrix:
    """Unique columns of a sparse real double matrix.

    The surviving columns come back in ascending lexicographic order,
    the first row of the matrix being the primary sort key, the second
    row the secondary key, and so on. NaN sorts after every other value
    and is never equal to itself, so a column carrying a NaN is never
    recognised as a duplicate of anything, including of an identical
    column. The work is done on the stored entries, and the dense matrix
    is never formed.

    Parameters
    ----------
    A : scipy sparse matrix
        Sparse real double (float64) matrix of any shape.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse real double matrix holding the unique columns of A.
    """

    # Check consistency
    _grumble(A)

    # Take a canonical compressed-column copy: row indices ascending within
    # each column, duplicate entries summed, and stored zeros dropped, so that
    # every stored entry is nonzero
    col_store = sps.csc_matrix(A, copy=True)
    col_store.sum_duplicates()
    col_store.eliminate_zeros()
    n_cols = col_store.shape[1]
    col_starts = col_store.indptr[:-1]
    col_lengths = np.diff(col_store.indptr)

    # Mark the columns that carry a NaN, which is never equal to itself
    entry_cols = np.repeat(np.arange(n_cols), col_lengths)
    nan_cols = np.zeros(n_cols, dtype=bool)
    nan_cols[entry_cols[np.isnan(col_store.data)]] = True

    # Sort the columns lexicographically, one stored entry at a time: every
    # column starts in one tie group, each pass sorts every group of two or
    # more by the next stored entry of its columns, and a group whose columns
    # have all run out holds equal columns, which stay in input order
    # DIV: 9ceaf873b9f3c5c635d54e
    order = np.arange(n_cols)
    tied_to_previous = np.zeros(n_cols, dtype=bool)
    tied_slots = np.arange(n_cols)
    tie_groups = np.zeros(n_cols, dtype=np.int64)
    entry_rank = 0
    while tied_slots.size > 0:
        # Fetch the stored entry of this rank in each tied column, if any
        tied_cols = order[tied_slots]
        has_entry = col_lengths[tied_cols] > entry_rank
        entry_ptrs = col_starts[tied_cols[has_entry]] + entry_rank
        entry_rows = np.zeros(tied_slots.size, dtype=np.int64)
        entry_vals = np.zeros(tied_slots.size, dtype=np.float64)
        entry_rows[has_entry] = col_store.indices[entry_ptrs]
        entry_vals[has_entry] = col_store.data[entry_ptrs]

        # Where two tied columns first differ, a column without an entry in
        # that row holds zero there, so an entry below zero sorts first, the
        # end of a column next and an entry above zero, NaN included, last;
        # below zero a later row sorts later, above zero a later row earlier
        entry_class = np.ones(tied_slots.size, dtype=np.int64)
        below_zero = has_entry & (entry_vals < 0)
        above_zero = has_entry & ~(entry_vals < 0)
        entry_class[below_zero] = 0
        entry_class[above_zero] = 2
        entry_rows[above_zero] = -entry_rows[above_zero]

        # Stable sort inside each tie group, whose positions are contiguous
        sort_idx = np.lexsort((entry_vals, entry_rows, entry_class, tie_groups))
        order[tied_slots] = tied_cols[sort_idx]
        has_entry = has_entry[sort_idx]
        entry_class = entry_class[sort_idx]
        entry_rows = entry_rows[sort_idx]
        entry_vals = entry_vals[sort_idx]

        # A new tie group starts where the group or the entry changes, and
        # two NaN entries in the same row tie
        same_vals = (entry_vals[1:] == entry_vals[:-1]) | (np.isnan(entry_vals[1:]) & np.isnan(entry_vals[:-1]))
        same_entry = (entry_class[1:] == entry_class[:-1]) & (entry_rows[1:] == entry_rows[:-1]) & same_vals
        group_start = np.ones(tied_slots.size, dtype=bool)
        group_start[1:] = (tie_groups[1:] != tie_groups[:-1]) | (~same_entry)
        new_groups = np.cumsum(group_start) - 1
        group_sizes = np.bincount(new_groups)

        # Columns that run out together are equal to the column before them
        tied_to_previous[tied_slots[(~group_start) & (~has_entry)]] = True

        # Carry on with the groups of two or more whose columns go on
        still_tied = (group_sizes[new_groups] > 1) & has_entry
        tied_slots = tied_slots[still_tied]
        tie_groups = new_groups[still_tied]
        entry_rank = entry_rank + 1

    # The first column of each run of equal columns survives, and since NaN is
    # not equal to itself every column of a run that carries a NaN is kept
    keep = (~tied_to_previous) | nan_cols[order]

    # Gather the surviving columns in sorted order, still sparse
    # DIV: 1d6318da6fd846746d51fe
    return sps.csc_matrix(col_store[:, order[keep]])


def _grumble(A: sps.spmatrix) -> None:
    """Input validation for spunicols.

    Parameters
    ----------
    A : scipy sparse matrix
        Must be a sparse real double matrix.
    """

    # A non-sparse object need not carry a dtype at all, so sparsity is
    # established before anything else
    # DIV: ed36db67558809c691812f
    if not sps.issparse(A):
        raise ValueError('A must be a sparse real double matrix.')

    # The dtype must be a number, which excludes bool and object
    if not np.issubdtype(A.dtype, np.number):
        raise ValueError('A must be a sparse real double matrix.')

    # A complex dtype is refused even when every stored value has a zero
    # imaginary part
    if np.issubdtype(A.dtype, np.complexfloating):
        raise ValueError('A must be a sparse real double matrix.')

    # The dtype must be float64: float32 and every integer width are refused
    if A.dtype != np.float64:
        raise ValueError('A must be a sparse real double matrix.')

    # The matrix must be two-dimensional, since scipy's sparse array types can be one-dimensional
    if A.ndim != 2:
        raise ValueError('A must be a sparse real double matrix.')
