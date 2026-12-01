"""
Prints permutation-symmetry summary for a
Spinach system.

Syntax:

    summary_symmetry(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_symmetry.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_symmetry.m

"""

from __future__ import annotations


from spintropy import num2str, report


def summary_symmetry(spin_system: dict, header: str) -> None:
    """Prints the permutation symmetry summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the symmetry table
    report(spin_system, header)
    report(spin_system, '=====================')
    report(spin_system, ' Group    Spins      ')
    report(spin_system, '---------------------')

    # Loop over the symmetry groups declared for the system
    for n in range(len(spin_system['comp']['sym_spins'])):
        # Number the symmetry-related spins from one
        # DIV: d4d51ee560636f0bafdb37
        spins = [int(k) + 1 for k in spin_system['comp']['sym_spins'][n]]

        # Assemble the row from runs of two and five spaces
        report(spin_system, '  ' + spin_system['comp']['sym_group'][n] + '     ' + num2str(spins))

    # Close the table
    report(spin_system, '=====================')


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_symmetry inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
