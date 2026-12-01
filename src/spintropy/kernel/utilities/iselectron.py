"""
Returns true if the particle is an electron. Syntax:

    verdict = iselectron(spin_spec)

Parameters:

    spin_spec - a Spinach particle specification

Outputs:

    verdict - True for an electron, False otherwise

Translated from iselectron.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=iselectron.m

"""

from __future__ import annotations


def iselectron(spin_spec: str) -> bool:
    """Returns True if the particle is an electron.

    Checks whether the spin specification string starts with 'E',
    which in the Spinach convention indicates an electron.

    Parameters
    ----------
    spin_spec : str
        A Spinach particle specification string.

    Returns
    -------
    bool
        True if the particle is an electron, False otherwise.
    """

    # Check consistency
    _grumble(spin_spec)

    # A simple matching check
    if spin_spec[0] in {'E'}:
        verdict = True
    else:
        verdict = False

    return verdict


def _grumble(spin_spec: str) -> None:
    """Input validation for iselectron.

    Parameters
    ----------
    spin_spec : str
        A Spinach particle specification string.
    """

    # Ensure spin_spec is a string
    if not isinstance(spin_spec, str):
        raise ValueError('spin_spec must be a character string.')

    # See if the spec is valid
    from spintropy import spin

    spin(spin_spec)
