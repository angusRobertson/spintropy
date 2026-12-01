"""
Returns True if the polyadic representation is real. Syntax:

    answer = isreal(p)

Parameters:

    p      - a Polyadic object

Outputs:

    answer - True if all numeric data in the object is real

Translated from @polyadic/isreal.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/isreal.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Polyadic


def isreal(p: Polyadic) -> bool:
    """Check whether all numeric data in the polyadic is real.

    Realness here is a property of the stored type, not of the stored
    values: a core declared complex with a zero imaginary part makes
    the whole polyadic complex.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    bool
        True if every core, prefix and suffix is real-typed, False
        as soon as one of them is not.
    """
    # Check the core array
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if not _is_real_element(p.cores[n][k]):
                return False

    # Check prefix and suffix arrays
    for n in range(len(p.prefix)):
        if not _is_real_element(p.prefix[n]):
            return False
    for n in range(len(p.suffix)):
        if not _is_real_element(p.suffix[n]):
            return False

    # All data is real
    return True


def _is_real_element(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> bool:
    """Check whether a single core, prefix or suffix element is real-typed."""
    from spintropy import Opium, Polyadic, TtClass

    # Nested polyadics recurse
    if isinstance(obj, Polyadic):
        return isreal(obj)

    # A tensor train dispatches to its own overload
    if isinstance(obj, TtClass):
        from spintropy.kernel.overloads.ttclass.isreal import isreal as tt_isreal

        return tt_isreal(obj)

    # DIV: 6c9d4a2f8b1e07a35c4d19
    if isinstance(obj, Opium):
        return False

    # Everything else is settled by the declared dtype, dense or sparse
    return bool(np.isrealobj(obj))
