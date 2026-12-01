"""
PMLG5 phase sequence as described in the paper by Vinogradova,
Madhu and Vega (https://doi.org/10.1016/S0009-2614(99)01174-4).

Syntax:

    phi = pmlg5(n)

Parameters:

    n   - a positive integer number

Outputs:

    phi - the phase of the n-th pulse in
          PMLG sequence, radians

Translated from pmlg5.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pmlg5.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Vinogradov1999', 'Phase-modulated Lee-Goldburg decoupling')
def pmlg5(n: int) -> float:
    """Returns the phase of the n-th pulse in the PMLG5 sequence (radians)."""

    # Check consistency
    _grumble(n)

    # A whole-number float passes validation and must index an array as an integer
    n = int(n)

    # PMLG5 phase sequence (degrees)
    # fmt: off
    phi_sequence = np.array([
        339.22, 297.65, 256.08, 214.51, 172.94,
        352.94,  34.51,  76.08, 117.65, 159.22,
        159.22, 117.65,  76.08,  34.51, 352.94,
        172.94, 214.51, 256.08, 297.65, 339.22
    ])
    # fmt: on

    # Loop correctly over the sequence, n being numbered from one
    phi = (np.pi / 180.0) * phi_sequence[(n - 1) % 20]

    return phi


def _grumble(n: int) -> None:
    """Input validation for pmlg5."""

    if not np.isscalar(n) or not np.isreal(n) or n < 1 or n != int(n):
        raise ValueError('n must be a positive integer scalar.')
