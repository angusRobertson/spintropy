"""
Converts Hartree energy units into J/mol.
A Hartree is twice the ground state ionisation energy of
the hydrogen atom.

Syntax:

    energy = hartree2joule(energy)

Parameters:

    energy  - a numerical array of energies in
              Hartree units

Outputs:

    energy  - a numerical array of energies in
              Joules

Translated from hartree2joule.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hartree2joule.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def hartree2joule(energy: float | np.ndarray) -> float | np.ndarray:
    """Converts Hartree energy units into J/mol."""

    # Check consistency
    _grumble(energy)

    # Perform the conversion
    energy = 2625499.62 * energy

    return energy


def _grumble(energy: float | np.ndarray) -> None:
    """Input validation for hartree2joule."""

    # Check that the argument is real and numeric
    if not isinstance(energy, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(energy):
        raise ValueError('the argument must be an array of real numbers.')
    if isinstance(energy, np.ndarray) and not np.isrealobj(energy):
        raise ValueError('the argument must be an array of real numbers.')
