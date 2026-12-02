"""
Prints console banners. This is an internal function of the kernel,
user calls are discouraged. Syntax:

    banner(spin_system, identifier)

Parameters:

    identifier - a character string with the banner name,
                 see function text

Translated from banner.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=banner.m

"""

from __future__ import annotations

from spintropy import report


def banner(spin_system: dict, identifier: str) -> None:
    """Prints a formatted console banner.

    Parameters
    ----------
    spin_system : dict
        Spinach data object used for reporting.
    identifier : str
        The banner name. Valid options are: 'version_banner',
        'spin_system_banner', 'basis_banner', 'sequence_banner',
        'optimcon', 'optimisation'.
    """

    # Check consistency
    _grumble(identifier)

    # Print the banner
    if identifier == 'version_banner':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        # DIV: 6d1f2a04c7be3915ea87dc
        report(spin_system, '=              SPINTROPY v2.13             =')
        report(spin_system, '=                                          =')
        # DIV: 4b8e07c3fd52a19b6e40cf
        report(spin_system, '=                author list               =')
        report(spin_system, '=                                          =')
        report(spin_system, '=               documentation              =')
        report(spin_system, '=                                          =')
        report(spin_system, '=                   book                   =')
        report(spin_system, '=                                          =')
        report(spin_system, '=                MIT License               =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    elif identifier == 'spin_system_banner':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        report(spin_system, '=               SPIN SYSTEM                =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    elif identifier == 'basis_banner':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        report(spin_system, '=                BASIS SET                 =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    elif identifier == 'sequence_banner':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        report(spin_system, '=              PULSE SEQUENCE              =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    elif identifier == 'optimcon':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        report(spin_system, '=             OPTIMAL CONTROL              =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    elif identifier == 'optimisation':
        report(spin_system, ' ')
        report(spin_system, '============================================')
        report(spin_system, '=                                          =')
        report(spin_system, '=               OPTIMISATION               =')
        report(spin_system, '=                                          =')
        report(spin_system, '============================================')
        report(spin_system, ' ')

    else:
        raise ValueError('unknown banner.')


def _grumble(identifier: str) -> None:
    """Consistency enforcement for banner inputs.

    Parameters
    ----------
    identifier : str
        Must be a character string.
    """

    # Validate that identifier is a string
    if not isinstance(identifier, str):
        raise ValueError('identifier must be a character string.')
