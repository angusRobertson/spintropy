"""
Returns the g-tensor of the specified spin at the input
orientation.

Syntax:

    g = gtensorof(spin_system, spin_number)

Parameters:

    spin_number - a positive integer specifying the number
                  of the spin in the sys['comp']['isotopes'] list
                  (0-based index)

Outputs:

    g - a 3x3 matrix in Bohr magneton units

Note: the same convention (mu=-mu_b*g*S/hbar) is used for
      the nuclei, meaning that their g-tensors are much
      smaller than those of electrons.

Translated from gtensorof.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gtensorof.m

"""

from __future__ import annotations

import numpy as np


def gtensorof(
    spin_system: dict,
    spin_number: int,
) -> np.ndarray:
    """Returns the g-tensor of the specified spin."""

    # Check consistency
    _grumble(spin_system, spin_number)

    # Compute the g-tensor
    g = (
        -np.asarray(spin_system['inter']['zeeman']['ddscal'][spin_number])
        * spin_system['inter']['gammas'][spin_number]
        * spin_system['tols']['hbar']
        / spin_system['tols']['muB']
    )

    return g


def _grumble(
    spin_system: dict,
    spin_number: int,
) -> None:
    """Input validation for gtensorof."""

    if not all(key in spin_system for key in ('inter', 'tols')):
        raise ValueError('spin system object does not contain the required information.')

    if not np.isscalar(spin_number) or not np.isreal(spin_number) or spin_number < 0 or spin_number != int(spin_number):
        raise ValueError('spin_number must be a non-negative real integer.')

    if spin_number >= spin_system['comp']['nspins']:
        raise ValueError('spin_number exceeds the number of spins in the system.')


# Some people's idea of [free speech] is that they are free
# to say what they like, but if anyone says anything back,
# that is an outrage.
#
# Winston Churchill
