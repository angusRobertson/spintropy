"""
Polyadic subtraction operation. Does not perform the actual sub-
traction, but instead stores the operands as a sum of unopened
Kronecker products. Syntax:

    c = minus(a, b)

Parameters:

    a, b   - Polyadic objects, or an Opium, a numeric array
             or a number beside one

Outputs:

    c      - Polyadic object

Note: use this operation sparingly - the subtractions are simply
      buffered, and all subsequent operations will be slower.

Translated from @polyadic/minus.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/minus.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Opium, Polyadic


def minus(
    a: Polyadic | Opium | np.ndarray | sps.spmatrix | complex, b: Polyadic | Opium | np.ndarray | sps.spmatrix | complex
) -> Polyadic:
    """Subtract b from a using polyadic representation.

    Parameters
    ----------
    a : Polyadic or Opium or numeric
        Left operand.
    b : Polyadic or Opium or numeric
        Right operand.

    Returns
    -------
    Polyadic
        The difference as a polyadic.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.plus import plus
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    # Just call plus with negated b, the product dispatching on b's class
    negated_b = mtimes(-1, b) if isinstance(b, Polyadic) else (-1) * b
    return plus(a, negated_b)
