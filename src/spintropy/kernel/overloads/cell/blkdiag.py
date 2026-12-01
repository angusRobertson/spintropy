"""
Block-diagonal cell array from two cell arrays; all
other elements are set to None. Syntax:

    C = blkdiag(A, B)

Parameters:

    A, B - lists of lists (2D cell arrays)

Outputs:

    C    - list of lists (2D cell array)

Translated from @cell/blkdiag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/blkdiag.m

"""

from __future__ import annotations


def blkdiag(a: list[list], b: list[list]) -> list[list]:
    """Build a block-diagonal 2D list from two 2D lists.

    The top-left block is filled with elements from *a*, the
    bottom-right block with elements from *b*, and the off-
    diagonal blocks are filled with ``None``.

    Parameters
    ----------
    a : list of lists
        First 2D cell array.

    b : list of lists
        Second 2D cell array.

    Returns
    -------
    c : list of lists
        Block-diagonal 2D cell array.
    """

    # Check consistency
    _grumble(a, b)

    # Decide the dimensions, an empty cell being 0x0
    rows_a, cols_a = len(a), len(a[0]) if a else 0
    rows_b, cols_b = len(b), len(b[0]) if b else 0

    # Total dimensions
    total_rows = rows_a + rows_b
    total_cols = cols_a + cols_b

    # Make an empty array
    c = [[None] * total_cols for _ in range(total_rows)]

    # Fill in the A block (top-left)
    for i in range(rows_a):
        for j in range(cols_a):
            c[i][j] = a[i][j]

    # Fill in the B block (bottom-right)
    for i in range(rows_b):
        for j in range(cols_b):
            c[rows_a + i][cols_a + j] = b[i][j]

    return c


def _grumble(a: list[list], b: list[list]) -> None:
    """Consistency enforcement for blkdiag inputs."""

    # Both inputs must be lists
    if not isinstance(a, list):
        raise ValueError('both A and B must be cell arrays.')
    if not isinstance(b, list):
        raise ValueError('both A and B must be cell arrays.')

    # Both inputs must be 2D (list of lists)
    if not all(isinstance(row, list) for row in a):
        raise ValueError('ndims of A and B must be 2.')
    if not all(isinstance(row, list) for row in b):
        raise ValueError('ndims of A and B must be 2.')
