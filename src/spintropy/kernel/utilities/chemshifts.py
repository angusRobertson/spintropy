"""
Returns the chemical shifts of every spin in the system relative
to the carrier frequency in the current magnet. Syntax:

    cs_ppm, cs_hz = chemshifts(spin_system)

Parameters:

    spin_system - spin system descriptor object

Outputs:

    cs_ppm      - chemical shifts in ppm

    cs_hz       - chemical shifts in Hz

Translated from chemshifts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=chemshifts.m

"""

from __future__ import annotations

import numpy as np


def chemshifts(spin_system: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns chemical shifts of every spin relative to carrier frequency.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object. Must contain
        spin_system['comp']['nspins'], spin_system['inter']['zeeman']['matrix'],
        and spin_system['inter']['basefrqs'].

    Returns
    -------
    cs_ppm : np.ndarray
        Chemical shifts in ppm, shape (nspins,).

    cs_hz : np.ndarray
        Chemical shifts in Hz, shape (nspins,).
    """

    # Check consistency
    _grumble(spin_system)

    # Number of spins
    nspins = spin_system['comp']['nspins']

    # Preallocate outputs
    cs_ppm = np.zeros(nspins)
    cs_hz = np.zeros(nspins)

    # Fill the outputs
    for n in range(nspins):
        # Get isotropic Zeeman frequencies
        iso = np.trace(spin_system['inter']['zeeman']['matrix'][n]) / 3

        # Subtract carrier
        iso = iso - spin_system['inter']['basefrqs'][n]

        # Convert into ppm
        cs_ppm[n] = 1e6 * iso / spin_system['inter']['basefrqs'][n]

        # Convert into Hz
        cs_hz[n] = -iso / (2 * np.pi)

    return cs_ppm, cs_hz


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for chemshifts inputs."""

    if 'comp' not in spin_system or 'inter' not in spin_system:
        raise ValueError('the spin system object does not contain the required information.')


# I have never understood why it is 'greed' to want to
# keep the money you have earned, but not greed to want
# to take somebody else's money.
#
# Thomas Sowell
