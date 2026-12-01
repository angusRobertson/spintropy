"""
Returns the isotropic Zeeman offset of the specified spin from
the pure magnetogyric ratio frequency in the current magnet.
Syntax:

    offs = offsetof(spin_system, idx)

Parameters:

    idx   - index of the spin in sys['isotopes']
            list (0-based), use idxof() to find
            index by the text label

Outputs:

    offs  - offset from the pure magnetogyric
            ratio frequency at the current field, Hz

Translated from offsetof.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=offsetof.m

"""

from __future__ import annotations

import numpy as np


def offsetof(spin_system: dict, idx: int | np.integer) -> complex | np.complexfloating:
    """Returns the isotropic Zeeman offset of a spin from the bare
    magnetogyric ratio frequency.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    idx : int
        Index (0-based) of the spin in the isotopes list.

    Returns
    -------
    float
        Offset from the pure magnetogyric ratio frequency, Hz.
    """

    # Check consistency
    _grumble(spin_system, idx)

    # Pull out the Zeeman tensor
    offs = np.array(spin_system['inter']['zeeman']['matrix'][idx], dtype=complex)

    # Subtract the magnet frequency term
    offs = offs - np.eye(3) * spin_system['inter']['basefrqs'][idx]

    # Get the isotropic part in Hz
    offs = np.trace(offs) / 3
    offs = -offs / (2 * np.pi)

    return offs


def _grumble(spin_system: dict, idx: int) -> None:
    """Consistency enforcement for offsetof inputs."""

    if not (isinstance(idx, (int, np.integer)) and idx >= 0):
        raise ValueError('idx must be a non-negative integer.')

    if idx >= len(spin_system['comp']['isotopes']):
        raise ValueError('idx exceeds the number of particles in the system.')


# At the height of the IRAs terrorist campaign on mainland
# Britain in December 1974, a bomb was lobbed through the
# front window of the In & Out - the Naval and Military Club,
# then in Piccadilly. Exploding, it knocked everyone off
# their feet, including the barman Robbins, and trashed the
# Long Bar. But in the silence that followed came an unwave-
# ring request of senior member Commander Vaughan Williams:
# "Another pink gin please, Robbins."
#
# Tim Newark, in the Spectator
