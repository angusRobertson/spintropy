"""
Returns True for non-empty tensor train objects. Syntax:

    answer = isnumeric(tt)

Parameters:

    tt     - tensor train object

Outputs:

    answer - True for non-empty tensor train objects

Translated from @ttclass/isnumeric.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/isnumeric.m

"""

from __future__ import annotations


def isnumeric(tt: object) -> bool:
    """Return True if tt is a non-empty tensor train."""
    from spintropy import TtClass

    return isinstance(tt, TtClass) and len(tt.cores) > 0
