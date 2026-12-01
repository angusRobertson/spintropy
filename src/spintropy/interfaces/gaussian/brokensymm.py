"""
Exchange coupling estimation from a pair of DFT logs using
Yamaguchi equation. The notation is:

                        H=-2J*(Sa.Sb)

Syntax:

    J = brokensymm(props_sing, props_trip)

Parameters:

    props_sing  - the output of gparse for the singlet
                  state of the biradical

    props_trip  - the output of gparse for the triplet
                  state of the biradical

Outputs:

    J           - an order-of-magnitude (really rough)
                  estimate of exchange coupling, Hz

Translated from brokensymm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=brokensymm.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


def _grumble(props_sing: dict, props_trip: dict) -> None:
    """Consistency enforcement."""
    if 'energy' not in props_sing:
        raise ValueError('props_sing["energy"] field is missing.')
    if 'energy' not in props_trip:
        raise ValueError('props_trip["energy"] field is missing.')
    if 's_sq' not in props_sing:
        raise ValueError('props_sing["s_sq"] field is missing.')
    if 's_sq' not in props_trip:
        raise ValueError('props_trip["s_sq"] field is missing.')


@add_citation('Schurkus2020', 'Broken-symmetry exchange coupling estimate')
def brokensymm(props_sing: dict, props_trip: dict) -> float:
    """Estimate exchange coupling from broken-symmetry DFT.

    Uses the Yamaguchi equation (Eq 6 in https://doi.org/10.1063/1.5144696).

    Parameters
    ----------
    props_sing : dict
        Output of gparse for the singlet state of the biradical.
    props_trip : dict
        Output of gparse for the triplet state of the biradical.

    Returns
    -------
    J : float
        Order-of-magnitude estimate of exchange coupling in Hz.
    """

    # Check consistency
    _grumble(props_sing, props_trip)

    # Yamaguchi equation
    denom = props_sing['s_sq'] - props_trip['s_sq']
    energy_gap = props_trip['energy'] - props_sing['energy']

    # Equal <S^2> values divide by zero, which gives Inf or NaN in doubles and raises in a Python float
    # DIV: cf8ffa7dd70004b0a01c31
    if denom == 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            J = np.float64(energy_gap) / np.float64(denom)
    else:
        J = energy_gap / denom

    # Convert from Hartree to Hz
    J = 6.57968974479e15 * J

    return J
