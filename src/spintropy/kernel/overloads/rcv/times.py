"""
Multiplies an RCV sparse matrix by a numeric scalar, in either
operand order. Syntax:

    c = times(a, b)

Parameters:

    a, b - an RCV sparse matrix and a numeric
           scalar, in either order

Outputs:

    c    - RCV sparse matrix

Note: the * operator of an RCV object calls mtimes, which scales
      by a numeric scalar in exactly the same way, so this method
      is reached by name only.

Note: a new object is returned, and neither argument is modified.

Note: the multiplier is reduced to a plain number before it
      multiplies, so that a 1x1 array or a 1x1 sparse multiplier
      cannot give the stored value array a shape or a storage
      class of its own.

Translated from @rcv/times.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/times.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.rcv import _is_numeric
from spintropy.kernel.overloads.rcv.rcv import _is_scalar


def times(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> Rcv:
    """Multiply an RCV sparse matrix by a numeric scalar, in either order.

    Parameters
    ----------
    a, b : Rcv or numeric scalar
        Exactly one of the two must be an RCV sparse matrix; the other
        must be a numeric scalar, which may be a Python number, a numpy
        scalar, a 1x1 array or a 1x1 scipy sparse matrix.

    Returns
    -------
    Rcv
        A new RCV sparse matrix whose stored values have been multiplied
        by the scalar. Neither argument is modified, and the row and
        column index arrays and the dimensions are unchanged.
    """

    # Check consistency
    _grumble(a, b)

    # RCV sparse by a scalar
    # KEEP: 63c0608c6ffe6fb0370f1c
    # DIV: 9b2893eca07ffc20af9b7e
    if isinstance(a, Rcv):
        c = a.copy()
        c.val = c.val * _scalar_value(b)

    # Scalar by RCV sparse
    else:
        c = b.copy()
        c.val = c.val * _scalar_value(a)

    return c


def _scalar_value(obj: Any) -> Any:
    """The single number held by a scalar multiplier, as a plain numeric value.

    DIV: 9b2893eca07ffc20af9b7e
    """

    # A 1x1 sparse matrix has to be densified before the value can be read out
    if sps.issparse(obj):
        return obj.toarray().ravel(order='F')[0]

    # Read out the single element of a 1x1 array
    return np.asarray(obj).ravel(order='F')[0]


def _grumble(
    a: Any,
    b: Any,
) -> None:
    """Consistency enforcement for times.

    Parameters
    ----------
    a, b : Rcv or numeric scalar
        Exactly one must be an RCV sparse matrix; the other must be
        numeric and must hold exactly one element.
    """

    # Exactly one of the two arguments must be an RCV sparse matrix
    if isinstance(a, Rcv) == isinstance(b, Rcv):
        raise ValueError('exactly one of the arguments must be an RCV sparse matrix.')

    # The other argument must be a numeric scalar
    if isinstance(a, Rcv):
        scalar_arg = b
    else:
        scalar_arg = a
    if (not _is_numeric(scalar_arg)) or (not _is_scalar(scalar_arg)):
        raise ValueError('multiplication is only defined by numeric scalars.')
