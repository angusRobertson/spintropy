"""
MATLAB's isnumeric, for the values a Python caller writes. Syntax:

    answer = isnumeric(x)

Parameters:

    x - any value

Outputs:

    answer - True for a number, a numeric array, a list or tuple that
             makes a numeric array, or a numeric sparse matrix; False
             for anything else

Python's bool is a subclass of int, so an isinstance gate lets True through
and converts it as 1. MATLAB's isnumeric(true) is false, and so it is here,
for a bool, a bool array and a bool sparse matrix. A list that mixes a bool
with a number is a numeric array, as MATLAB's [true 1] is a double.

This function has no MATLAB counterpart in Spinach - it is the one obvious way
for a grumble helper to make MATLAB's isnumeric test.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/isnumeric.html

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def isnumeric(x: object) -> bool:
    """Returns True if x is numeric as MATLAB's isnumeric means it.

    Parameters
    ----------
    x : object
        Any value.

    Returns
    -------
    bool
        True for a number, a numeric array, a list or tuple that makes a
        numeric array, or a numeric sparse matrix, and False otherwise.
    """

    # Check consistency
    _grumble(x)

    # A Python number of any size is numeric, and a bool is not: a very large int would make an object array below
    if isinstance(x, (int, float, complex)):
        return not isinstance(x, bool)

    # A sparse matrix carries its own class
    if sps.issparse(x):
        return bool(np.issubdtype(x.dtype, np.number))

    # Anything else goes through an array, and a ragged nesting does not make one
    try:
        element_class = np.asarray(x).dtype
    except ValueError:
        return False
    return bool(np.issubdtype(element_class, np.number))


def _grumble(x: object) -> None:
    """Input validation for isnumeric: every value is a valid question, so there is nothing to refuse.

    Parameters
    ----------
    x : object
        Any value.
    """
