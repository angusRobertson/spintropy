"""
Replicates specified rows of a matrix or list a
specified number of times. Syntax:

    B = reprows(A, row_nums, rep_counts)

Parameters:

    A          - a numeric matrix (ndarray) or a list of lists;
                 a flat list or a 1-D array is a single column

    row_nums  - array of row indices to replicate (0-based)

    rep_counts - array of positive integers specifying
                 how many copies of each row to make

Output:

    B          - same type as A

Translated from reprows.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=reprows.m

"""

from __future__ import annotations

import numpy as np


def reprows(A: np.ndarray | list, row_nums: np.ndarray | list, rep_counts: np.ndarray | list) -> np.ndarray | list:
    """Replicates specified rows of a matrix.

    Parameters
    ----------
    A : numpy.ndarray or list
        A numeric matrix or a list of lists. A flat list or a 1-D array is a single column.
    row_nums : numpy.ndarray or list
        Row indices to replicate (0-based).
    rep_counts : numpy.ndarray or list
        Positive integers specifying how many copies of each row to make.

    Returns
    -------
    numpy.ndarray or list
        Same type as A, with specified rows replicated.
    """

    # Check consistency
    _grumble(A, row_nums, rep_counts)

    # Convert inputs to numpy arrays
    row_nums = np.asarray(row_nums, dtype=int)
    rep_counts = np.asarray(rep_counts, dtype=int)

    # Replication counts for every row
    n = _row_count(A)
    rep_map = np.ones(n, dtype=int)
    rep_map[row_nums] = rep_counts

    # Build row index vector
    row_idx = np.repeat(np.arange(n), rep_map)

    # Extract and replicate the elements of a list, which stay what they were
    # DIV: 5d301baee24b9cb3517c5d
    if isinstance(A, list):
        return [list(A[k]) if isinstance(A[k], list) else A[k] for k in row_idx]

    # Extract and replicate a single column
    if A.ndim < 2:
        return np.atleast_1d(A)[row_idx]

    # Extract and replicate
    return A[row_idx, :]


def _row_count(A: np.ndarray | list) -> int:
    """Number of rows: a flat list and an array of fewer than two dimensions are a single column."""
    return len(A) if isinstance(A, list) or A.ndim >= 1 else 1


def _grumble(A: np.ndarray | list, row_nums: np.ndarray | list, rep_counts: np.ndarray | list) -> None:
    """Consistency enforcement for reprows inputs."""

    if not isinstance(A, (np.ndarray, list)):
        raise ValueError('A must be numeric or a list.')
    if isinstance(A, list) and any(isinstance(row, list) for row in A):
        if not all(isinstance(row, list) and len(row) == len(A[0]) for row in A):
            raise ValueError('a list of lists must hold rows of one length.')

    row_nums = np.asarray(row_nums)
    rep_counts = np.asarray(rep_counts)

    if row_nums.ndim == 0:
        row_nums = row_nums.reshape(1)
    if rep_counts.ndim == 0:
        rep_counts = rep_counts.reshape(1)

    if (
        not np.isrealobj(row_nums)
        or row_nums.ndim != 1
        or np.any(~np.isfinite(row_nums))
        or np.any(row_nums < 0)
        or np.any(row_nums != np.floor(row_nums))
    ):
        raise ValueError('row_nums must be a vector of non-negative integers.')
    if (
        not np.isrealobj(rep_counts)
        or rep_counts.ndim != 1
        or np.any(~np.isfinite(rep_counts))
        or np.any(rep_counts < 1)
        or np.any(rep_counts != np.floor(rep_counts))
        or rep_counts.size != row_nums.size
    ):
        raise ValueError('rep_counts must match row_nums in size and contain positive integers.')
    if len(np.unique(row_nums)) != len(row_nums):
        raise ValueError('row_nums must not contain duplicates.')

    if np.any(row_nums >= _row_count(A)):
        raise ValueError('row_nums indices exceed matrix dimension.')
