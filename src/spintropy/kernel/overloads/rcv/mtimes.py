"""
Multiplication for RCV sparse matrices. Syntax:

    C = mtimes(A, B)

Parameters:

    A    - left operand

    B    - right operand

Outputs:

    C    - product A*B as a scipy.sparse matrix if
           both operands are RCV or sparse matrices

Note: when one of the operands is a numeric scalar the
      product is an RCV sparse matrix whose stored values
      have been scaled, and no dimension check is made.

Translated from @rcv/mtimes.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/mtimes.m

"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.sparse import sparse


def mtimes(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> Rcv | sps.spmatrix:
    """Multiply two objects, at least one of which is an RCV sparse matrix.

    Parameters
    ----------
    a : Rcv, scipy.sparse matrix or numeric scalar
        Left operand.
    b : Rcv, scipy.sparse matrix or numeric scalar
        Right operand.

    Returns
    -------
    Rcv or sps.spmatrix
        The product: an Rcv when one of the operands is a numeric
        scalar, and a scipy.sparse matrix when both operands are
        matrices.
    """

    # Check consistency
    _grumble(a, b)

    # RCV sparse by a scalar
    if isinstance(a, Rcv) and _is_scalar(b) and _is_numeric(b):
        # Work on a copy, so that the caller's operand is left unchanged
        # KEEP: 14ad928c8aa1c1a45a57d2
        c = a.copy()

        # Scale the stored values by the scalar
        # DIV: 2554703a3b3b68af12c135
        c.val = c.val * _scalar_value(b)

        return c

    # Scalar by RCV sparse
    elif isinstance(b, Rcv) and _is_scalar(a) and _is_numeric(a):
        # Work on a copy, so that the caller's operand is left unchanged
        # KEEP: 14ad928c8aa1c1a45a57d2
        c = b.copy()

        # Scale the stored values by the scalar
        # DIV: 2554703a3b3b68af12c135
        c.val = c.val * _scalar_value(a)

        return c

    # RCV sparse by RCV sparse
    elif isinstance(a, Rcv) and isinstance(b, Rcv):
        # Check dimension consistency
        if a.num_cols != b.num_rows:
            raise ValueError('inner matrix dimensions must agree.')

        # Result is a scipy sparse matrix
        # DIV: 65d6941ad8eb9dc9b8d250
        return sparse(a) @ sparse(b)

    # RCV sparse by a scipy sparse matrix
    elif isinstance(a, Rcv) and sps.issparse(b):
        # Check dimension consistency
        if a.num_cols != b.shape[0]:
            raise ValueError('inner matrix dimensions must agree.')

        # Result is a scipy sparse matrix
        # DIV: 65d6941ad8eb9dc9b8d250
        return sparse(a) @ b

    # Scipy sparse matrix by RCV sparse
    elif sps.issparse(a) and isinstance(b, Rcv):
        # Check dimension consistency
        if a.shape[1] != b.num_rows:
            raise ValueError('inner matrix dimensions must agree.')

        # Result is a scipy sparse matrix
        # DIV: 65d6941ad8eb9dc9b8d250
        return a @ sparse(b)

    else:
        # Complain and bomb out, which the grumble above makes unreachable
        # KEEP: 638fd8f44616e1ed7ea0ff
        raise ValueError('the operand combination is not supported by RCV multiplication.')


def _is_numeric(obj: Any) -> bool:
    """True for a numeric operand: every RCV object, and any number or array that is not boolean."""

    # Every RCV object counts as numeric
    if isinstance(obj, Rcv):
        return True

    # A Python bool is an int, but a boolean does not count as numeric
    if isinstance(obj, bool):
        return False
    if isinstance(obj, (int, float, complex)):
        return True
    if sps.issparse(obj):
        return bool(np.issubdtype(obj.dtype, np.number))
    if isinstance(obj, (np.ndarray, np.generic)):
        return bool(np.issubdtype(obj.dtype, np.number))
    return False


def _numel(obj: Any) -> int:
    """Number of elements, from an RCV object's dimensions, counting structural zeroes.

    DIV: c83559fb677d39276b87bf
    """

    # The element count of an RCV object is the product of its dimensions
    if isinstance(obj, Rcv):
        return obj.num_rows * obj.num_cols

    # scipy sparse .size counts STORED elements, so the shape is used instead
    if sps.issparse(obj):
        return math.prod(int(dim) for dim in obj.shape)
    return int(np.asarray(obj).size)


def _is_scalar(obj: Any) -> bool:
    """True for an operand with exactly one element, which includes a 1x1 array."""

    return _numel(obj) == 1


def _scalar_value(obj: Any) -> Any:
    """The single number held by a scalar operand, as a plain numeric value.

    DIV: 2554703a3b3b68af12c135
    """

    # A 1x1 RCV object may hold duplicate entries, which its sparse form sums
    if isinstance(obj, Rcv):
        return obj.val.sum()

    # A 1x1 sparse matrix has to be densified before the value can be read out
    if sps.issparse(obj):
        return obj.toarray().ravel(order='F')[0]

    # Read out the single element of a 1x1 array
    return np.asarray(obj).ravel(order='F')[0]


def _grumble(a: Any, b: Any) -> None:
    """Consistency enforcement for mtimes.

    Parameters
    ----------
    a : Rcv, scipy.sparse matrix or numeric scalar
        Left operand.
    b : Rcv, scipy.sparse matrix or numeric scalar
        Right operand.
    """

    # At least one of the operands must be an RCV sparse matrix
    if (not isinstance(a, Rcv)) and (not isinstance(b, Rcv)):
        raise ValueError('at least one input must be an RCV sparse matrix.')

    # A right operand that is not RCV must be sparse or a numeric scalar
    if (
        isinstance(a, Rcv)
        and (not isinstance(b, Rcv))
        and (not sps.issparse(b))
        and ((not _is_numeric(b)) or (not _is_scalar(b)))
    ):
        raise ValueError('the second input must be an RCV sparse matrix, a Matlab sparse matrix, or a numeric scalar.')

    # A left operand that is not RCV must be sparse or a numeric scalar
    if (
        isinstance(b, Rcv)
        and (not isinstance(a, Rcv))
        and (not sps.issparse(a))
        and ((not _is_numeric(a)) or (not _is_scalar(a)))
    ):
        raise ValueError('the first input must be an RCV sparse matrix, a Matlab sparse matrix, or a numeric scalar.')
