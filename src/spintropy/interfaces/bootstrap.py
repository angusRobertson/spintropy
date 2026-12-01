"""
A minimal spin_system structure required to call many
Spinach functions. Use this function if your system is
not a spin system, and you simply want to use one of
Spinach functions outside the context. Syntax:

    spin_system = bootstrap(volume)

Parameters:

    volume - the content of sys['output'] in the bootstrap
             call, set to 'hush' to make the resulting
             object suppress console output; defaults to
             'console'

Outputs:

    spin_system  - empty but valid Spinach spin system
                   description object

Translated from bootstrap.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bootstrap.m

"""

from __future__ import annotations


from spintropy import create, basis


def _grumble(volume: str) -> None:
    """Consistency enforcement."""
    if not isinstance(volume, str):
        raise ValueError('volume must be a character string.')


def bootstrap(volume: str = 'console') -> dict:
    """Create a minimal spin_system structure required to call many
    Spinach functions.

    Parameters
    ----------
    volume : str, optional
        The content of sys['output'] in the bootstrap call.
        Set to 'hush' to make the resulting object suppress
        console output. Default is 'console'.

    Returns
    -------
    spin_system : dict
        Empty but valid Spinach spin system description object.
    """

    # Check consistency
    _grumble(volume)

    # Ghost spin
    sys = {'magnet': 0, 'isotopes': ['G']}

    # No spin interactions
    inter = {'zeeman': {'matrix': [None]}, 'coupling': {'matrix': [[None]]}}

    # No hygienic checks
    sys['disable'] = ['hygiene']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    sys['output'] = volume
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    return spin_system
