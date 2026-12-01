"""
Subtracts one RCV object from another. Syntax:

    a = minus(a, b)

Parameters:

    a     - left operand

    b     - right operand

Outputs:

    a     - result a-b as an RCV sparse matrix

Note: the subtraction is plus(a, (-1)*b) and nothing else, so it
      inherits every restriction plus has. Two RCV operands always
      take the RCV addition branch, 1x1 included, so they subtract
      when their sizes match. A numeric scalar on either side is
      refused, and so is a 1x1 operand that is not an RCV object,
      sparse included.

Note: neither operand is modified. The private copies are taken
      inside plus and mtimes, so this function needs none of its own.

Translated from @rcv/minus.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/minus.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.mtimes import mtimes
from spintropy.kernel.overloads.rcv.plus import plus
from spintropy.kernel.overloads.rcv.rcv import Rcv


def minus(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> Rcv:
    """Subtract one RCV sparse matrix from another.

    Parameters
    ----------
    a : Rcv, scipy.sparse matrix or numeric scalar
        Left operand.
    b : Rcv, scipy.sparse matrix or numeric scalar
        Right operand.

    Returns
    -------
    Rcv
        The difference a-b, as an RCV sparse matrix.
    """

    # Check consistency
    _grumble(a, b)

    # Just call plus
    return plus(a, _negate(b))


def _negate(b: Any) -> Any:
    """The product (-1)*b, with the multiplication dispatched on the class of b.

    DIV: d776c8643b3c1f0324b653
    """

    # An RCV operand sends the * through the class's own mtimes method
    if isinstance(b, Rcv):
        return mtimes(-1, b)

    # Everything else takes the built-in multiplication
    return (-1) * b


def _grumble(
    a: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
    b: Rcv | sps.spmatrix | np.ndarray | int | float | complex | np.integer | np.floating | np.complexfloating,
) -> None:
    """Consistency enforcement for minus.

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
