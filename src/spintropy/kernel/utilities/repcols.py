"""
Replicates specified columns of a matrix or list a
specified number of times. Syntax:

    B = repcols(A, col_nums, rep_counts)

Parameters:

    A          - a numeric matrix (ndarray) or a list of lists;
                 a flat list or a 1-D array is a single row

    col_nums  - array of column indices to replicate (0-based)

    rep_counts - array of positive integers specifying
                 how many copies of each column to make

Output:

    B          - same type as A

Translated from repcols.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=repcols.m

"""

from __future__ import annotations

import numpy as np


def repcols(A: np.ndarray | list, col_nums: np.ndarray | list, rep_counts: np.ndarray | list) -> np.ndarray | list:
    """Replicates specified columns of a matrix.

    Parameters
    ----------
    A : numpy.ndarray or list
        A numeric matrix or a list of lists. A flat list or a 1-D array is a single row.
    col_nums : numpy.ndarray or list
        Column indices to replicate (0-based).
    rep_counts : numpy.ndarray or list
        Positive integers specifying how many copies of each column to make.

    Returns
    -------
    numpy.ndarray or list
        Same type as A, with specified columns replicated.
    """

    # Check consistency
    _grumble(A, col_nums, rep_counts)

    # Convert inputs to numpy arrays
    col_nums = np.asarray(col_nums, dtype=int)
    rep_counts = np.asarray(rep_counts, dtype=int)

    # Replication counts for every column
    n = _column_count(A)
    rep_map = np.ones(n, dtype=int)
    rep_map[col_nums] = rep_counts

    # Build column index vector
    col_idx = np.repeat(np.arange(n), rep_map)

    # Extract and replicate the elements of a list, which stay what they were
    # DIV: 16e3712d6f9989e7cc6a3c
    if isinstance(A, list):
        if A and isinstance(A[0], list):
            return [[row[k] for k in col_idx] for row in A]
        return [A[k] for k in col_idx]

    # Extract and replicate a single row
    if A.ndim < 2:
        return np.atleast_1d(A)[col_idx]

    # Extract and replicate
    return A[:, col_idx]


def _column_count(A: np.ndarray | list) -> int:
    """Number of columns: a flat list and an array of fewer than two dimensions are a single row."""
    if isinstance(A, list):
        return len(A[0]) if A and isinstance(A[0], list) else len(A)
    return A.shape[1] if A.ndim >= 2 else A.size


def _grumble(A: np.ndarray | list, col_nums: np.ndarray | list, rep_counts: np.ndarray | list) -> None:
    """Consistency enforcement for repcols inputs."""

    if not isinstance(A, (np.ndarray, list)):
        raise ValueError('A must be numeric or a list.')
    if isinstance(A, list) and any(isinstance(row, list) for row in A):
        if not all(isinstance(row, list) and len(row) == len(A[0]) for row in A):
            raise ValueError('a list of lists must hold rows of one length.')

    col_nums = np.asarray(col_nums)
    rep_counts = np.asarray(rep_counts)

    if col_nums.ndim == 0:
        col_nums = col_nums.reshape(1)
    if rep_counts.ndim == 0:
        rep_counts = rep_counts.reshape(1)

    if col_nums.ndim != 1 or np.any(col_nums < 0) or np.any(col_nums != np.floor(col_nums)):
        raise ValueError('col_nums must be a vector of non-negative integers.')
    if (
        rep_counts.ndim != 1
        or np.any(rep_counts < 1)
        or np.any(rep_counts != np.floor(rep_counts))
        or rep_counts.size != col_nums.size
    ):
        raise ValueError('rep_counts must match col_nums in size and contain positive integers.')
    if len(np.unique(col_nums)) != len(col_nums):
        raise ValueError('col_nums must not contain duplicates.')

    if np.any(col_nums >= _column_count(A)):
        raise ValueError('col_nums indices exceed matrix dimension.')
