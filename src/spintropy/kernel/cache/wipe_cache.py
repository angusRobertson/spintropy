"""
Forces a wipe of the Spinach cache folder. Syntax:

    wipe_cache(spin_system)

Parameters:

    spin_system - Spinach object with information (stored
                  in spin_system['sys']['scratch']) about the
                  cache folder location

Output:

    an attempt is made to delete all Spinach-specific
    files in spin_system['sys']['scratch']; this would fail
    quietly if file system permissions are insufficient

Translated from wipe_cache.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wipe_cache.m

"""

from __future__ import annotations

import os

from spintropy import cacheman, report


def wipe_cache(spin_system: dict | None = None) -> None:
    """Forces a wipe of the Spinach cache folder by setting the cache
    memory horizon to zero and calling cacheman.

    Parameters
    ----------
    spin_system : dict, optional
        The Spinach data structure. Must contain
        spin_system['sys']['scratch'] with the cache folder location.
        If omitted, ``bootstrap('hush')`` supplies the default, which
        is what makes this usable as a command-line entry point.
    """

    # Defaults for calls from the command line
    if spin_system is None:
        from spintropy import bootstrap

        spin_system = bootstrap('hush')

    # Check consistency
    _grumble(spin_system)

    # Inform the user
    report(spin_system, 'cache wipe requested by the user...')

    # Set cache memory horizon to zero on a copy, leaving the caller's tolerances alone
    spin_system = {**spin_system, 'tols': {**spin_system.get('tols', {}), 'cache_mem': 0}}

    # Call cache management
    cacheman(spin_system)


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for wipe_cache.

    Parameters
    ----------
    spin_system : dict
        Must contain spin_system['sys']['scratch'] pointing to
        an existing directory.
    """
    if 'sys' not in spin_system or 'scratch' not in spin_system.get('sys', {}):
        raise ValueError('scratch folder location information is missing.')
    if not os.path.isdir(spin_system['sys']['scratch']):
        raise ValueError('the specified scratch folder does not exist.')
