"""
Returns the size of the matrix represented by a tensor train.
Syntax:

    s = size(tt)
    s = size(tt, dim)

Parameters:

    tt  - a tensor train representation of a matrix

    dim - (optional) integer specifying the dimension: 0 for the
          number of rows, 1 for the number of columns

Outputs:

    s   - a list [m, n] of integers specifying both dimensions
          when dim is not supplied, otherwise the single integer
          dimension that was requested

Note: for large tensor trains m and n can be very large; Python
      integers have arbitrary precision, so they do not overflow.

Translated from @ttclass/size.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/size.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from spintropy import TtClass


def size(tt: TtClass, dim: int | None = None) -> list[int] | int:
    """Return the size of the matrix represented by the tensor train.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.
    dim : int, optional
        If 0, return number of rows. If 1, return number of columns.
        If None, return [nrows, ncols].

    Returns
    -------
    list or int
        [nrows, ncols] if dim is None, otherwise the size along dim.
    """

    # Multiply up the row and column mode sizes of the cores
    ncores = len(tt.cores)
    m = 1
    n = 1
    for k in range(ncores):
        m *= tt.cores[k][0].shape[1]
        n *= tt.cores[k][0].shape[2]

    # Return both dimensions, or the one requested
    if dim is None:
        return [int(m), int(n)]
    elif dim == 0:
        return int(m)
    elif dim == 1:
        return int(n)
    else:
        raise ValueError('incorrect call syntax.')
