"""
Returns True if the specification is a nucleus. Syntax:

    verdict = isnucleus(spin_spec)

Parameters:

    spin_spec - a character string

Outputs:

    verdict - True for a nucleus, False otherwise

Translated from isnucleus.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=isnucleus.m

"""

from __future__ import annotations


def isnucleus(spin_spec: str) -> bool:
    """Returns True if the specification is a nucleus.

    A nucleus is defined by exclusion: any spin specification that
    is not an electron, cavity mode, phonon mode, transmon, ghost,
    neutron or muon. The check examines both the first character
    and the full string against known non-nuclear types.

    Parameters
    ----------
    spin_spec : str
        A Spinach particle specification string.

    Returns
    -------
    bool
        True if the particle is a nucleus, False otherwise.
    """

    # Check consistency
    _grumble(spin_spec)

    # A simple name matching check
    if spin_spec[0] in {'E', 'C', 'V', 'T'} or spin_spec in {'G', 'E', 'N', 'M'}:
        verdict = False
    else:
        verdict = True

    return verdict


def _grumble(spin_spec: str) -> None:
    """Input validation for isnucleus.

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
