"""
The transpose of an RCV sparse matrix. Syntax:

    a = transpose(a)

Parameters:

    a   - an RCV sparse matrix

Outputs:

    a   - transposed RCV matrix

Note: this is the plain transpose and it does NOT conjugate. The
      conjugating variant is a separate file, ctranspose.py.

Note: the .T property of an RCV object calls this method, which
      may also be called by name.

Note: a new object is returned, and the argument is not modified.

Translated from @rcv/transpose.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/transpose.m

"""

from __future__ import annotations

from spintropy.kernel.overloads.rcv.rcv import Rcv


def transpose(a: Rcv) -> Rcv:
    """Transpose an RCV sparse matrix, without conjugating.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    Rcv
        A new RCV sparse matrix holding the transpose of a, with its
        two index arrays and its two dimensions swapped and its values
        left untouched. The argument is not modified.
    """

    # Check consistency
    _grumble(a)

    # Work on a copy, so that the caller's matrix is left unchanged
    # KEEP: 63c0608c6ffe6fb0370f1c
    a = a.copy()

    # Efficiently swap rows and columns
    # KEEP: 7e35ee7302055c3d4775f5
    a.col, a.row = a.row, a.col

    # Update row and column dimension information
    # KEEP: 7e35ee7302055c3d4775f5
    a.num_cols, a.num_rows = a.num_rows, a.num_cols

    return a


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for transpose.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    # The input must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
