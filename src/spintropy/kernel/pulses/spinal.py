"""
SPINAL phase sequences as described in the paper by Fung, Khitrin
and Ermolaev (https://doi.org/10.1006/jmre.1999.1896). Syntax:

                        phi = spinal(n)

Parameters:

    n   - a positive integer number

Outputs:

    phi - the phase of the n-th pulse in
          SPINAL sequence, radians

Translated from spinal.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spinal.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Fung2000', 'SPINAL broadband decoupling')
def spinal(n: int) -> float:
    """Returns the phase of the n-th pulse in the SPINAL sequence."""

    # Check consistency
    _grumble(n)

    # A whole-number float passes validation and must index an array as an integer
    n = int(n)

    # Spinal phase sequence
    # fmt: off
    phi_sequence = np.array([
        10,  350, 15, 345, 20, 340, 15, 345, 350, 10,  345,
        15,  340, 20, 345, 15, 350, 10, 345, 15,  340, 20,
        345, 15,  10, 350, 15, 345, 20, 340, 15,  345, 350,
        10,  345, 15, 340, 20, 345, 15, 10,  350, 15,  345,
        20,  340, 15, 345, 10, 350, 15, 345, 20,  340, 15,
        345, 350, 10, 345, 15, 340, 20, 345, 15
    ], dtype=float)
    # fmt: on

    # Loop correctly over the table, the pulse number n counting from one
    phi = (np.pi / 180) * phi_sequence[(n - 1) % 64]

    return phi


def _grumble(n: int) -> None:
    """Input validation for spinal."""
    if not np.isscalar(n) or not np.isreal(n) or n < 1 or n != int(n):
        raise ValueError('n must be a positive integer scalar.')


# The key to performance is elegance, not
# battalions of special cases.
#
# Jon Bentley, Doug McIlroy
