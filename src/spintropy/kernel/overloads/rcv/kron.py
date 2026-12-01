"""
Kronecker product between two RCV sparse matrices. Syntax:

    c = kron(a, b)

Parameters:

    a      - left RCV sparse matrix

    b      - right RCV sparse matrix

Outputs:

    c      - RCV sparse matrix

Note: row and column indices are zero-based, so the block
      offsets read a.row*b.num_rows and a.col*b.num_cols.

Note: RCV storage permits duplicate (row, col) pairs, and this
      function carries them through - one output entry for each
      pair of input entries. The Kronecker product is bilinear,
      so summing the duplicates downstream gives the same matrix
      as merging them beforehand would.

Translated from @rcv/kron.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/kron.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.gpuArray import gpu_array
from spintropy.kernel.overloads.rcv.rcv import Rcv


def kron(a: Rcv, b: Rcv) -> Rcv:
    """Kronecker product of two RCV sparse matrices.

    Parameters
    ----------
    a : Rcv
        Left RCV sparse matrix.
    b : Rcv
        Right RCV sparse matrix.

    Returns
    -------
    Rcv
        The Kronecker product, in RCV storage. Neither operand is
        modified.
    """

    # Check consistency
    _grumble(a, b)

    # Compute the output dimensions
    new_num_rows = a.num_rows * b.num_rows
    new_num_cols = a.num_cols * b.num_cols

    # Align locations
    # GAP: e90cb7b8bd8516b1fd5de7
    if a.is_gpu or b.is_gpu:
        a = gpu_array(a)
        b = gpu_array(b)

    # Build the Cartesian product of entry indices, with the left index
    # cycling fastest, which is what ndgrid followed by (:) produces
    # KEEP: d88b3fba8ced4bab258d6a
    idx_a = np.tile(np.arange(a.val.size, dtype=np.int64), b.val.size)
    idx_b = np.repeat(np.arange(b.val.size, dtype=np.int64), a.val.size)

    # Offset every left-hand entry by a whole block of the right-hand matrix
    # DIV: f2a2ae5d1197bb10f89d21
    new_row = a.row[idx_a] * b.num_rows + b.row[idx_b]
    new_col = a.col[idx_a] * b.num_cols + b.col[idx_b]

    # Multiply the paired values
    new_val = a.val[idx_a] * b.val[idx_b]

    # Assemble the output RCV object
    c = Rcv(new_row, new_col, new_val, new_num_rows, new_num_cols)
    c.is_gpu = a.is_gpu or b.is_gpu

    return c


def _grumble(a: Rcv, b: Rcv) -> None:
    """Consistency enforcement for kron inputs.

    Parameters
    ----------
    a : Rcv
        Left operand, which must be an RCV sparse matrix.
    b : Rcv
        Right operand, which must be an RCV sparse matrix.
    """

    # Both operands must be RCV sparse matrices
    if (not isinstance(a, Rcv)) or (not isinstance(b, Rcv)):
        raise ValueError('both inputs must be RCV sparse matrices.')
