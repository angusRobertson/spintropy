"""
Hash table based stable duplicate row eliminator,
for use with large sparse matrices where MATLAB's
unique(...,'rows') is too slow. Syntax:

    A = unihash(A)

Parameters:

    A - a large and sparse matrix

Outputs:

    A - same matrix with duplicate
        rows deleted, keeping the
        first occurrence of each

Translated from unihash.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=unihash.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import md5_hash, parfor


def _unihash_algorithm(k: int | np.integer, A: np.ndarray | sps.spmatrix) -> str:
    """One row of the hash table."""

    # Row k of the matrix, densified when it arrives in a sparse format
    # DIV: 27eb8b24ef894402eee414
    row = A[k, :]
    if sps.issparse(row):
        row = row.toarray()

    # MD5 hash of that row
    return md5_hash(np.asarray(row).ravel())


def unihash(A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Delete duplicate rows, keeping the first occurrence of each.

    Parameters
    ----------
    A : numpy.ndarray or scipy.sparse matrix
        A large and sparse matrix.

    Returns
    -------
    numpy.ndarray or scipy.sparse matrix
        The same matrix with duplicate rows deleted, keeping the first
        occurrence of each and leaving the surviving rows in their
        original order.
    """

    # Check consistency
    _grumble(A)

    # Build an MD5 hash table
    hash_table = parfor(_unihash_algorithm, range(A.shape[0]), (A,))

    # Redundant row index using a hash table: the position at which each
    # distinct hash first occurs, recorded in order of first occurrence
    # DIV: 65462774ae3f39670b946d
    first_seen: dict[str, int] = {}
    for k, row_hash in enumerate(hash_table):
        if row_hash not in first_seen:
            first_seen[row_hash] = k

    # Rows to keep, ascending because Python dictionaries preserve
    # insertion order and the keys were inserted in row order
    idx = np.fromiter(first_seen.values(), dtype=int, count=len(first_seen))

    # Elimination
    A = A[idx, :]

    return A


def _grumble(A: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for unihash inputs."""

    # A sparse matrix is numeric too, so both storage kinds are admitted
    if not (isinstance(A, np.ndarray) or sps.issparse(A)):
        raise ValueError('A must be a numeric matrix.')

    # The dtype must be numeric, so logical, character and object arrays are
    # refused, and the matrix must be two-dimensional
    if not np.issubdtype(A.dtype, np.number) or A.ndim != 2:
        raise ValueError('A must be a numeric matrix.')
