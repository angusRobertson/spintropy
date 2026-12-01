"""
Returns the conjugate transpose of an RCV sparse matrix. Syntax:

    a = ctranspose(a)

Parameters:

    a   - an RCV sparse matrix

Outputs:

    a   - an RCV sparse matrix

Note: rcv.py binds this function to the .H property; it is
      otherwise called by name.

Note: a new object is returned, and the argument is not modified.

Translated from @rcv/ctranspose.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/ctranspose.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.rcv import Rcv


def ctranspose(a: Rcv) -> Rcv:
    """Conjugate-transpose an RCV sparse matrix.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    Rcv
        A new RCV sparse matrix holding the conjugate transpose of a,
        with its two index arrays and its two dimensions swapped and
        its values conjugated. The argument is not modified.
    """

    # Check consistency
    _grumble(a)

    # Take a private copy, so that the caller's matrix is left untouched
    # KEEP: 63c0608c6ffe6fb0370f1c
    a = a.copy()

    # Efficiently swap rows and columns
    # KEEP: 0ea2b76562cefd558a265d
    a.col, a.row = a.row, a.col

    # Update row and column dimension information
    # KEEP: 0ea2b76562cefd558a265d
    a.num_cols, a.num_rows = a.num_rows, a.num_cols

    # Conjugate values
    a.val = np.conj(a.val)

    return a


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for ctranspose.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    # The input must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
