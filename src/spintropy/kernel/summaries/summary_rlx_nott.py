"""
Prints Nottingham DNP relaxation-rate summary for a
Spinach system.

Syntax:

    summary_rlx_nott(spin_system)

Parameters:

    spin_system  - Spinach spin system description object

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_rlx_nott.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_rlx_nott.m

"""

from __future__ import annotations

from spintropy import num2str, report


def summary_rlx_nott(spin_system: dict) -> None:
    """Prints the Nottingham DNP relaxation-rate table."""

    # Check consistency
    _grumble(spin_system)

    # Print the relaxation-rate table
    report(spin_system, ' ')
    report(spin_system, '=== Nottingham DNP relaxation theory ===')
    report(spin_system, 'Electron R1: ' + num2str(spin_system['rlx']['nott_r1e']) + ' Hz')
    report(spin_system, 'Electron R2: ' + num2str(spin_system['rlx']['nott_r2e']) + ' Hz')
    report(spin_system, 'Nuclear R1:  ' + num2str(spin_system['rlx']['nott_r1n']) + ' Hz')
    report(spin_system, 'Nuclear R2:  ' + num2str(spin_system['rlx']['nott_r2n']) + ' Hz')
    report(spin_system, '========================================')


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for summary_rlx_nott inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
