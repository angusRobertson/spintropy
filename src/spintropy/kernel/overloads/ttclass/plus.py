"""
Tensor train addition operation. Does not perform the actual addition,
but instead concatenates the operands until such time as recompression
becomes absolutely necessary. Syntax:

    c = plus(a, b)

Parameters:

    a - a tensor train object

    b - a tensor train object

Outputs:

    c - a tensor train object

Translated from @ttclass/plus.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/plus.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def plus(a: TtClass, b: TtClass) -> TtClass:
    """Add two tensor trains lazily.

    Concatenates the train buffers of the two operands rather
    than performing the actual addition. The sum is evaluated
    later when recompression takes place.

    Parameters
    ----------
    a : TtClass
        First operand.
    b : TtClass
        Second operand.

    Returns
    -------
    TtClass
        The lazy sum of the two tensor trains.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.unit_like import unit_like

    # Validate the input
    if not isinstance(a, TtClass) or not isinstance(b, TtClass):
        raise ValueError('both operands must be tensor train objects.')
    if len(a.cores) != len(b.cores) or not np.array_equal(sizes(a), sizes(b)):
        raise ValueError('dimension mismatch in tensor trains.')

    a = copy.deepcopy(a)
    b_coeff = b.coeff.copy()
    b_tolerance = b.tolerance.copy()

    # Write the sum object
    a.coeff = np.concatenate([a.coeff, b_coeff])
    for k in range(len(a.cores)):
        a.cores[k] = a.cores[k] + [copy.deepcopy(c) for c in b.cores[k]]
    a.tolerance = np.concatenate([a.tolerance, b_tolerance])

    # Filter out zero coefficients
    pos = np.nonzero(a.coeff)[0]
    if len(pos) > 0:
        a.coeff = a.coeff[pos]
        for k in range(len(a.cores)):
            a.cores[k] = [a.cores[k][i] for i in pos]
        a.tolerance = a.tolerance[pos]
    else:
        a = 0 * unit_like(a)

    return a
