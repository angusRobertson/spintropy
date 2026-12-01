"""
Adds things to RCV sparse matrices. Syntax:

    c = plus(a, b)

Parameters:

    a  - left operand

    b  - right operand

Outputs:

    c  - sum a+b, RCV sparse matrix

Note: the addition is a concatenation of the three storage arrays,
      so the result holds duplicate (row, col) pairs. Those are
      summed only when the object is handed to sparse() or full(),
      which is what makes this container cheap to add to.

Note: two RCV operands always take the RCV addition branch, 1x1
      included. A 1x1 operand that is not an RCV object, sparse
      included, is a numeric scalar and is refused.

Translated from @rcv/plus.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/plus.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.rcv import _is_numeric
from spintropy.kernel.overloads.rcv.rcv import _is_scalar


def plus(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> Rcv:
    """Add two RCV sparse matrices, or an RCV sparse matrix and a scipy sparse matrix.

    Parameters
    ----------
    a : Rcv or sps.spmatrix or numeric scalar
        Left operand.
    b : Rcv or sps.spmatrix or numeric scalar
        Right operand.

    Returns
    -------
    Rcv
        The sum a+b, as an RCV sparse matrix.
    """

    # Check consistency
    _grumble(a, b)

    # Process the special cases
    if isinstance(a, Rcv) and (not isinstance(b, Rcv)) and _is_scalar(b) and _is_numeric(b):
        # Explain the refusal to add a scalar to an RCV object
        raise ValueError('adding a scalar makes a matrix non-sparse; inflate manually first.')

    # Add a scalar to an RCV sparse matrix
    elif isinstance(b, Rcv) and (not isinstance(a, Rcv)) and _is_scalar(a) and _is_numeric(a):
        # Explain the refusal to add a scalar to an RCV object
        raise ValueError('adding a scalar makes a matrix non-sparse; inflate manually first.')

    # Add two RCV sparse matrices
    elif isinstance(a, Rcv) and isinstance(b, Rcv):
        # Check for dimension match
        if a.num_rows != b.num_rows or a.num_cols != b.num_cols:
            raise ValueError('matrix sizes must match.')

        # Align locations
        # GAP: 45b5a8a515d051e79f0b56
        if a.is_gpu or b.is_gpu:
            from spintropy.kernel.overloads.rcv.gpuArray import gpu_array

            a = gpu_array(a)
            b = gpu_array(b)

        # RCV addition
        # DIV: dbaf832135eff4ab6608b3
        c = a.copy()
        c.row = np.concatenate((c.row, b.row))
        c.col = np.concatenate((c.col, b.col))
        c.val = np.concatenate((c.val, b.val))
        return c

    # RCV sparse + scipy sparse
    elif isinstance(a, Rcv) and sps.issparse(b):
        # Check for dimension match
        if a.num_rows != b.shape[0] or a.num_cols != b.shape[1]:
            raise ValueError('matrix sizes must match.')

        # Recursive call
        return plus(a, Rcv(b))

    # scipy sparse + RCV sparse
    elif isinstance(b, Rcv) and sps.issparse(a):
        # Check for dimension match
        if b.num_rows != a.shape[0] or b.num_cols != a.shape[1]:
            raise ValueError('matrix sizes must match.')

        # Recursive call
        return plus(Rcv(a), b)

    # Complain and bomb out
    # KEEP: 1db6feb0405e999d655b1d
    raise ValueError('operand combination is not supported by RCV addition.')


def _grumble(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> None:
    """Consistency enforcement for plus inputs."""

    # At least one operand must be an RCV sparse matrix
    if (not isinstance(a, Rcv)) and (not isinstance(b, Rcv)):
        raise ValueError('at least one input must be an RCV sparse matrix.')

    # A non-RCV right operand must be a sparse matrix or a numeric scalar
    if (
        isinstance(a, Rcv)
        and (not isinstance(b, Rcv))
        and (not sps.issparse(b))
        and ((not _is_numeric(b)) or (not _is_scalar(b)))
    ):
        raise ValueError('the second input must be an RCV sparse matrix, a Matlab sparse matrix, or a numeric scalar.')

    # A non-RCV left operand must be a sparse matrix or a numeric scalar
    if (
        isinstance(b, Rcv)
        and (not isinstance(a, Rcv))
        and (not sps.issparse(a))
        and ((not _is_numeric(a)) or (not _is_scalar(a)))
    ):
        raise ValueError('the first input must be an RCV sparse matrix, a Matlab sparse matrix, or a numeric scalar.')
