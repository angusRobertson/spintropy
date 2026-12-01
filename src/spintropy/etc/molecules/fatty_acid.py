"""
Spin system approximating that of a fatty acid. Syntax:

    sys, inter = fatty_acid(nprotons)

Parameters:

    nprotons - the number of protons that the spin
               system should have

Outputs:

    sys, inter - input data structures for Spinach

Translated from fatty_acid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fatty_acid.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def _grumble(nprotons: int) -> None:
    """Consistency enforcement."""
    if (
        not isinstance(nprotons, (int, np.integer))
        or not np.isreal(nprotons)
        or not np.isscalar(nprotons)
        or not np.isfinite(nprotons)
        or (nprotons - 3) % 2 != 0
        or (nprotons - 3) // 2 < 1
    ):
        raise ValueError('nprotons must be an odd finite real integer at least 5.')


def fatty_acid(nprotons: int) -> tuple[dict, dict]:
    """Spin system approximating that of a fatty acid.

    Parameters
    ----------
    nprotons : int
        The number of protons that the spin system should have.

    Returns
    -------
    sys : dict
        Input data structure for Spinach.
    inter : dict
        Input data structure for Spinach.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk
    https://spindynamics.org/wiki/index.php?title=fatty_acid.m
    """
    # Check consistency
    _grumble(nprotons)

    # Isotope list
    sys = {}
    sys['isotopes'] = ['1H'] * nprotons

    # Chemical shifts
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['scalar'] = [None] * nprotons

    # Methyl group
    inter['zeeman']['scalar'][0] = 1.0
    inter['zeeman']['scalar'][1] = 1.0
    inter['zeeman']['scalar'][2] = 1.0

    # Linear ramp along the fatty acid chain, one shift per proton pair
    n_chain = (nprotons - 3) // 2
    ramp = mlinspace(1.5, 5.0, n_chain).tolist()
    for i, val in enumerate(ramp):
        inter['zeeman']['scalar'][3 + 2 * i] = val
    for i, val in enumerate(ramp):
        inter['zeeman']['scalar'][4 + 2 * i] = val

    # J-couplings
    inter['coupling'] = {}
    inter['coupling']['scalar'] = [[None] * nprotons for _ in range(nprotons)]
    inter['coupling']['scalar'][0][1] = 20
    inter['coupling']['scalar'][1][2] = 20
    inter['coupling']['scalar'][2][0] = 20
    inter['coupling']['scalar'][0][3] = 7
    inter['coupling']['scalar'][0][4] = 7
    inter['coupling']['scalar'][1][3] = 7
    inter['coupling']['scalar'][1][4] = 7
    inter['coupling']['scalar'][2][3] = 7
    inter['coupling']['scalar'][2][4] = 7

    # Chain couplings from the first proton of each pair
    for n in range(3, nprotons - 3, 2):
        inter['coupling']['scalar'][n][n + 1] = 15 + np.random.randn()
        inter['coupling']['scalar'][n][n + 2] = 7 + np.random.randn()
        inter['coupling']['scalar'][n][n + 3] = 7 + np.random.randn()

    # Chain couplings from the second proton of each pair
    for n in range(4, nprotons - 2, 2):
        inter['coupling']['scalar'][n][n + 1] = 7 + np.random.randn()
        inter['coupling']['scalar'][n][n + 2] = 7 + np.random.randn()

    return sys, inter
