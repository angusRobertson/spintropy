"""
Subtracts cell arrays element-by-element. Syntax:

    C = minus(A, B)

Parameters:

    A, B - lists of identical topology, or one list
           and one numeric object

Outputs:

    C    - the resulting list

Translated from @cell/minus.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/minus.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps


def minus(a: list | np.ndarray | sps.spmatrix, b: list | np.ndarray | sps.spmatrix) -> list:
    """Element-wise subtraction of lists (cell arrays).

    Supports list-list, list-numeric, and numeric-list
    subtraction.

    Parameters
    ----------
    a : list or numeric
        A list of numeric objects, or a single numeric object.

    b : list or numeric
        A list of numeric objects, or a single numeric object.

    Returns
    -------
    list
        The resulting list after element-wise subtraction.
    """

    # Check consistency
    _grumble(a, b)

    # Decide the topology
    if isinstance(a, list) and isinstance(b, list):
        # Subtract cell-by-cell
        c = [_subtract(a[n], b[n]) for n in range(len(a))]

    elif isinstance(a, list) and _is_numeric(b):
        # Subtract from each cell
        c = [_subtract(a[n], b) for n in range(len(a))]

    elif _is_numeric(a) and isinstance(b, list):
        # Subtract from each cell
        c = [_subtract(a, b[n]) for n in range(len(b))]

    else:
        # Complain and bomb out
        raise ValueError('unsupported argument combination.')

    return c


def _subtract(a: Any, b: Any) -> Any:
    """Subtract two cell elements: a nested list is a nested cell array, subtracted by this function again."""
    if isinstance(a, list) or isinstance(b, list):
        return minus(a, b)

    # A sparse matrix beside a dense matrix or a number gives a full answer
    if sps.issparse(a) and _is_numeric(b) and not sps.issparse(b):
        return a.toarray() - b
    if sps.issparse(b) and _is_numeric(a) and not sps.issparse(a):
        return a - b.toarray()
    return a - b


def _is_numeric(x: object) -> bool:
    """Return True if x is a numeric type (scalar, ndarray, or sparse)."""
    return isinstance(x, (int, float, complex, np.number, np.ndarray, sps.spmatrix))


def _grumble(a: list | np.ndarray | sps.spmatrix, b: list | np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for minus inputs."""

    if not isinstance(a, list) and not _is_numeric(a):
        raise ValueError('A must be either numeric or a cell array.')
    if not isinstance(b, list) and not _is_numeric(b):
        raise ValueError('B must be either numeric or a cell array.')
    if isinstance(a, list) and isinstance(b, list) and len(a) != len(b):
        raise ValueError('cell arrays must have the same topology.')
