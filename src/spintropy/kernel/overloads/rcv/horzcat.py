"""
Horizontal concatenation for RCV sparse matrices. Syntax:

    a = horzcat(a, b, ...)

Parameters:

    a, b, ...   - RCV sparse matrices, left to right

Outputs:

    a           - RCV sparse matrix

Note: the function is called by name, and no operand is
      modified.

Translated from @rcv/horzcat.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/horzcat.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.gpuArray import gpu_array
from spintropy.kernel.overloads.rcv.rcv import Rcv


def horzcat(*operands: Rcv) -> Rcv:
    """Concatenate any number of RCV sparse matrices side by side.

    Parameters
    ----------
    *operands : Rcv
        RCV sparse matrices, left to right, all carrying the same
        number of rows.

    Returns
    -------
    Rcv
        A new RCV sparse matrix carrying the entries of every operand in
        turn, each shifted right by the column counts of the operands to
        its left. No operand is modified.
    """

    # Check consistency
    _grumble(*operands)

    # Move all operands to the GPU if any of them is there
    # GAP: e90cb7b8bd8516b1fd5de7
    if any(operand.is_gpu for operand in operands):
        operands = tuple(gpu_array(operand) for operand in operands)

    # Shift column indices by the running column count
    # KEEP: bbcf9deff5c0b32c78cdd7
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    ncols = 0
    for operand in operands:
        rows.append(operand.row)
        cols.append(operand.col + ncols)
        vals.append(operand.val)
        ncols = ncols + operand.num_cols

    # Concatenate RCV arrays once, on a private copy of the first operand
    # DIV: 071f405b8a5ff8e4b5d728
    a = operands[0].copy()
    a.row = np.concatenate(rows)
    a.col = np.concatenate(cols)
    a.val = np.concatenate(vals)
    a.num_cols = ncols

    return a


def _grumble(*operands: Rcv) -> None:
    """Consistency enforcement for horzcat inputs.

    Parameters
    ----------
    *operands : Rcv
        Every operand must be an RCV sparse matrix, and all of them must
        carry the same number of rows.
    """

    # All operands must be RCV sparse matrices
    if not all(isinstance(operand, Rcv) for operand in operands):
        raise ValueError('all inputs must be RCV sparse matrices.')

    # Horizontal concatenation requires the row counts to agree
    if len({operand.num_rows for operand in operands}) > 1:
        raise ValueError('row counts must match for horizontal concatenation.')
