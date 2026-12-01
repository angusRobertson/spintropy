"""
A shorthand for inflating cell arrays of polyadics; this
inflates every component of the cell array. Syntax:

    A = inflate(A)

Parameters:

    A   - a list of polyadics

Outputs:

    A   - a list of matrices

Translated from @cell/inflate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/inflate.m

"""

from __future__ import annotations


def inflate(a: list) -> list:
    """Inflate every element of a list (typically polyadics).

    Calls the ``inflate`` method on each element if it exists,
    otherwise returns the element unchanged: ``inflate()``
    converts a polyadic to a full sparse matrix, and has no
    effect on objects that are already numeric arrays. A
    nested list is inflated all the way down.

    Parameters
    ----------
    a : list
        A list of objects that support an ``inflate()`` method
        (e.g. Polyadic objects), are already numeric, or are
        themselves such lists.

    Returns
    -------
    list
        A list with each element inflated.
    """

    # Inflate element by element
    result = []
    for element in a:
        if isinstance(element, list):
            # A nested list is a nested cell array
            result.append(inflate(element))
        elif hasattr(element, 'inflate'):
            result.append(element.inflate())
        else:
            # Already a numeric array, no effect
            result.append(element)

    return result
