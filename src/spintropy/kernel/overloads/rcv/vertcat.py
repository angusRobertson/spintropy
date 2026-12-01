"""
Vertical concatenation for RCV sparse matrices. Syntax:

    a = vertcat(a, b, ...)

Parameters:

    a, b, ...   - RCV sparse matrices, top to bottom

Outputs:

    a           - RCV sparse matrix

Note: a new object is returned, and no operand is modified.

Translated from @rcv/vertcat.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/vertcat.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.rcv import Rcv


def vertcat(*operands: Rcv) -> Rcv:
    """Stack any number of RCV sparse matrices one on top of the other.

    Parameters
    ----------
    *operands : Rcv
        RCV sparse matrices, top to bottom, all carrying the same
        number of columns.

    Returns
    -------
    Rcv
        A new RCV sparse matrix holding the entries of every operand in
        turn, each shifted down by the row counts of the operands above
        it. No operand is modified.
    """
    from spintropy.kernel.overloads.rcv.gpuArray import gpu_array

    # Check consistency
    _grumble(*operands)

    # Move all operands to the GPU if any of them is there
    # GAP: 8f8066bbd9697a0e5384b8
    if any(operand.is_gpu for operand in operands):
        operands = tuple(gpu_array(operand) for operand in operands)

    # Shift row indices by the running row count
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    nrows = 0
    for operand in operands:
        rows.append(operand.row + nrows)
        cols.append(operand.col)
        vals.append(operand.val)
        nrows = nrows + operand.num_rows

    # Concatenate RCV arrays once, on a private copy of the first operand
    # DIV: a37e1b5b7690b440f8c3a5
    # KEEP: dbf485d5fed865b33f9d8a
    a = operands[0].copy()
    a.row = np.concatenate(rows)
    a.col = np.concatenate(cols)
    a.val = np.concatenate(vals)
    a.num_rows = nrows

    return a


def _grumble(*operands: Rcv) -> None:
    """Consistency enforcement for vertcat inputs.

    Parameters
    ----------
    *operands : Rcv
        Every operand must be an RCV sparse matrix, and all of them must
        carry the same number of columns.
    """

    # All operands must be RCV sparse matrices
    if not all(isinstance(operand, Rcv) for operand in operands):
        raise ValueError('all inputs must be RCV sparse matrices.')

    # Vertical concatenation requires matching widths
    if len({operand.num_cols for operand in operands}) > 1:
        raise ValueError('column counts must match for vertical concatenation.')
