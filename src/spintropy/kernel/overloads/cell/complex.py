"""
A shorthand for making all elements of a cell array complex.
Syntax:

    A = make_complex(A)

Parameters:

    A   - a list of numeric objects (ndarray or sparse), or
          of further such lists

Outputs:

    A   - a list of numeric objects cast to complex dtype

Translated from @cell/complex.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/complex.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def make_complex(a: list) -> list:
    """Cast every element of a list to complex type.

    Parameters
    ----------
    a : list
        A list of numeric objects (np.ndarray or sparse matrices),
        or of further such lists.

    Returns
    -------
    list
        The same list with every element cast to complex dtype.
    """

    # Cast element by element
    result = []
    for element in a:
        if isinstance(element, list):
            result.append(make_complex(element))
        elif sps.issparse(element):
            result.append(element.astype(complex))
        elif isinstance(element, np.ndarray):
            result.append(element.astype(complex))
        else:
            result.append(complex(element))

    return result
