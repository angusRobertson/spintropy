"""
This function packages everything it receives into a list and
returns it back. This is useful for pulling information back from
various Spinach wrappers - call this as a pulse sequence. Syntax:

    answer = impound(*args)

Parameters:

    *args   - any number of parameters of any type

Outputs:

    answer  - all input parameters as a list

Translated from impound.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=impound.m

"""

from __future__ import annotations


def impound(*args: object) -> list:
    """Packages all received arguments into a list and returns it.

    Parameters
    ----------
    *args : any
        Any number of parameters of any type.

    Returns
    -------
    list
        All input parameters collected into a list.
    """

    # Return what was received
    return list(args)
