"""
Divides an RCV sparse matrix by a numeric scalar. Syntax:

    a = rdivide(a, k)

Parameters:

    a    - RCV sparse matrix

    k    - numeric scalar

Outputs:

    a    - RCV sparse matrix

Note: the / operator of an RCV object calls this method, which
      may also be called by name.

Note: a new object is returned, and the argument is not modified.

Note: the divisor is reduced to a plain number before it divides,
      so that a 1x1 array or a 1x1 sparse divisor cannot give the
      stored value array a shape or a storage class of its own.

Translated from @rcv/rdivide.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/rdivide.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.rcv import _is_numeric as _array_is_numeric
from spintropy.kernel.overloads.rcv.rcv import _is_scalar as _array_is_scalar


def rdivide(
    a: Rcv,
    k: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> Rcv:
    """Divide an RCV sparse matrix by a numeric scalar.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.
    k : numeric scalar
        The divisor, which may be a Python number, a numpy scalar, a
        1x1 array, a 1x1 scipy sparse matrix or a 1x1 Rcv object.

    Returns
    -------
    Rcv
        A new RCV sparse matrix whose stored values have been divided
        by the scalar. The argument is not modified, and the row and
        column index arrays and the dimensions are unchanged.
    """

    # Check consistency
    _grumble(a, k)

    # Work on a copy, so that the caller's matrix is left unchanged
    # KEEP: 63c0608c6ffe6fb0370f1c
    a = a.copy()

    # Divide stored values by the scalar
    # DIV: 7e7ece987c82439b7cf8bc
    # DIV: 00cffe03dcbfb1b95cb94f
    a.val = a.val / _scalar_value(k)

    return a


def _is_numeric(obj: Any) -> bool:
    """True for a numeric divisor: every RCV object, and any number or array that is not boolean.

    DIV: eab65591ab85c075d97354
    """

    # An RCV object answers for itself; everything else is an array question
    if isinstance(obj, Rcv):
        return obj.isnumeric()
    return _array_is_numeric(obj)


def _is_scalar(obj: Any) -> bool:
    """True for a divisor with one element: a 1x1 RCV object, or any one-element array.

    DIV: eab65591ab85c075d97354
    """

    # An RCV object is a scalar only when the matrix it represents is 1x1
    if isinstance(obj, Rcv):
        return (obj.num_rows == 1) and (obj.num_cols == 1)
    return _array_is_scalar(obj)


def _scalar_value(obj: Any) -> Any:
    """The single number held by a scalar divisor, as a plain numeric value.

    DIV: 7e7ece987c82439b7cf8bc
    """

    # A 1x1 RCV object may hold duplicate entries, which its sparse form sums
    if isinstance(obj, Rcv):
        return obj.val.sum()

    # A 1x1 sparse matrix has to be densified before the value can be read out
    if sps.issparse(obj):
        return obj.toarray().ravel(order='F')[0]

    # Read out the single element of a 1x1 array
    return np.asarray(obj).ravel(order='F')[0]


def _grumble(
    a: Any,
    k: Any,
) -> None:
    """Consistency enforcement for rdivide.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    k : numeric scalar
        Must be numeric and must hold exactly one element.
    """

    # The first input must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the first argument must be an RCV sparse matrix.')

    # The divisor must be a numeric scalar
    if (not _is_numeric(k)) or (not _is_scalar(k)):
        raise ValueError('division is only defined for numeric scalars.')
