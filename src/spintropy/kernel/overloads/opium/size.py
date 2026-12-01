"""
The size of the matrix represented by the Opium. Syntax:

    answer = size(op, dim=None)

Parameters:

    op  - an Opium object

    dim - optional, dimension whose size is required
          (0 for rows, 1 for columns)

Outputs:

    answer - a list [nrows, ncols] or an integer: the two-element
             list when dim is not supplied, otherwise the single
             integer dimension that was requested

Note: the dimension index is zero-based - 0 for rows and 1 for
      columns - matching numpy's axis numbering and the three sibling
      size overloads on @polyadic, @rcv and @ttclass.

Note: the size vector is a Python list, as in the three sibling
      overloads. A caller that wants a genuine tuple should read the
      Opium.shape property, which is a fixed-width tuple on every path.

Translated from @opium/size.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=opium/size.m

"""

from __future__ import annotations

import numpy as np

from spintropy import Opium


def size(op: Opium, dim: int | None = None) -> list[int] | int:
    """Return the size of the matrix represented by an Opium.

    Parameters
    ----------
    op : Opium
        An Opium object.

    dim : int or None, optional
        If 0, return the number of rows. If 1, return the number of
        columns. If None, return ``[nrows, ncols]``.

    Returns
    -------
    list or int
        ``[nrows, ncols]`` if dim is None, otherwise the size along dim.
    """

    # The function is called directly, so it checks the class of its argument
    # DIV: e8b2e8fed07473c96bafab
    if not isinstance(op, Opium):
        raise ValueError('input must be an Opium object.')

    # Check consistency
    if dim is not None:
        _grumble(dim)

    # Compose the answer
    if dim is None:
        # Both dimensions, as a list
        # DIV: b9cd6c70b93cd1ddef3396
        answer = [op.dim, op.dim]
    elif dim == 0:
        answer = op.dim
    elif dim == 1:
        answer = op.dim
    else:
        # Unreachable behind the grumble
        # KEEP: 478add1d967c92b7abeccf
        raise ValueError('invalid call syntax.')

    return answer


def _grumble(dim: int) -> None:
    """Consistency enforcement for size inputs."""

    # The dimension selector is indexed from zero
    # DIV: c1d48e269bd5cbc88824ee
    # The message names the opium class
    # DIV: 873ba5fb0dbc6c4a16faab
    if not np.isscalar(dim) or dim not in (0, 1):
        raise ValueError('for an opium object, dim must be 0 or 1.')
