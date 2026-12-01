"""
Divides a tensor train object by a scalar. Syntax:

    c = rdivide(a, b)

Parameters:

    a - a TtClass object

    b - a numeric scalar

Outputs:

    c - a TtClass object

Translated from @ttclass/rdivide.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/rdivide.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def rdivide(a: TtClass, b: float | complex) -> TtClass:
    """Divide a tensor train by a scalar (element-wise).

    Parameters
    ----------
    a : TtClass
        The tensor train to divide.
    b : scalar
        The scalar divisor.

    Returns
    -------
    TtClass
        The scaled tensor train.
    """
    from spintropy import TtClass

    # Division of tensor train by a scalar
    if isinstance(a, TtClass) and np.isscalar(b):
        a = copy.deepcopy(a)

        # Divide the coefficients and update the tolerances
        a.coeff = a.coeff / b
        a.tolerance = a.tolerance / abs(b)

        return a

    else:
        # Complain and bomb out
        raise ValueError('the first argument must be a tensor train and the second one a scalar.')
