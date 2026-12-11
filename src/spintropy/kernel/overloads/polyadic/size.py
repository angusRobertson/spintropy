"""
Returns the size of the matrix represented by the polyadic. Syntax:

    answer = size(p)
    answer = size(p, dim)

Parameters:

    p   - a Polyadic object

    dim - dimension whose size is required (0 for rows, 1 for cols)

Outputs:

    answer - a list [nrows, ncols] or an integer

Translated from @polyadic/size.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/size.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Polyadic


def size(p: Polyadic, dim: int | None = None) -> list[int] | int:
    """Return the size of the matrix represented by the polyadic.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.
    dim : int, optional
        If 0, return number of rows. If 1, return number of columns.
        If None, return [nrows, ncols].

    Returns
    -------
    list or int
        [nrows, ncols] if dim is None, otherwise the size along dim.
    """
    # Check consistency
    if dim is not None:
        _grumble(dim)

    # Combine stored implicit dimensions with matrix dimensions
    core_dims = list(p.core_dims[0])
    for k in range(len(core_dims)):
        if core_dims[k] is None:
            core_dims[k] = _get_shape(p.cores[0][k])

    # Get row dimension
    if len(p.prefix) > 0:
        # The leftmost matrix in the prefix
        nrows = _get_shape(p.prefix[0])[0]
    else:
        # The cores of the polyadic
        nrows = 1
        for dims in core_dims:
            nrows *= dims[0]

    # Get column dimension
    if len(p.suffix) > 0:
        # The rightmost matrix in the suffix
        ncols = _get_shape(p.suffix[-1])[1]
    else:
        # The cores of the polyadic
        ncols = 1
        for dims in core_dims:
            ncols *= dims[1]

    # Compose the answer
    if dim is None:
        answer = [int(nrows), int(ncols)]
    elif dim == 0:
        answer = int(nrows)
    elif dim == 1:
        answer = int(ncols)
    else:
        raise ValueError('invalid call syntax.')

    return answer


def _get_shape(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> tuple[int, int]:
    """Get the shape of a numeric object or Polyadic."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return tuple(size(obj))
    if len(getattr(obj, 'shape', ())) > 0:
        return obj.shape
    # Scalar
    return (1, 1)


def _grumble(dim: int) -> None:
    """Consistency enforcement for dim argument."""
    if not np.isscalar(dim) or dim not in (0, 1):
        raise ValueError('for a polyadic object, dim must be 0 or 1')
