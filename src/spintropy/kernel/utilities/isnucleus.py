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

    Parameters
    ----------
    spin_spec : str
        A particle specification string.

    Returns
    -------
    verdict : bool
        True for a nucleus, False otherwise.
    """

    # Check consistency
    _grumble(spin_spec)

    # Valid physical nuclear labels begin with their mass number
    # DIV: 40450824f37fa3c7ed4725
    verdict = '0' <= spin_spec[0] <= '9'

    return verdict


def _grumble(spin_spec: str) -> None:
    """Consistency enforcement."""
    if not isinstance(spin_spec, str):
        raise ValueError('spin_spec must be a character string.')

    # See if the spec is valid
    from spintropy import spin

    spin(spin_spec)
