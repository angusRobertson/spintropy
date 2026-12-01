"""
Prints Zeeman interaction tensor summary for a
Spinach system.

Syntax:

    summary_zeeman(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_zeeman.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_zeeman.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report, mat2sphten, num2str, sphten2mat


def summary_zeeman(spin_system: dict, header: str) -> None:
    """Prints the Zeeman interaction tensor summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the summary table
    report(spin_system, header)
    report(
        spin_system,
        '=======================================================================================================',
    )
    report(
        spin_system,
        '#    Spin  2S+1                      Matrix                      Tr/3         norm[rank1]  norm[rank2] ',
    )
    report(
        spin_system,
        '-------------------------------------------------------------------------------------------------------',
    )

    # Loop over the spins of the system
    nspins = spin_system['comp']['nspins']
    for n in range(nspins):
        # Spins with no Zeeman tensor assigned are skipped entirely
        # DIV: 62842c651761347cdd06dc
        zeeman_matrix = spin_system['inter']['zeeman']['matrix'][n]
        if zeeman_matrix is None:
            continue
        zeeman_matrix = np.asarray(zeeman_matrix)
        if zeeman_matrix.size == 0:
            continue

        # Get the isotropic part
        iso = np.trace(zeeman_matrix) / 3

        # Get the first and second rank parts
        _, rank1, rank2 = mat2sphten(zeeman_matrix)
        rank1 = sphten2mat(None, rank1, None)
        rank2 = sphten2mat(None, None, rank2)

        # Format the three rows of the tensor, adding zero to clear a negative zero as num2str does
        # DIV: 10f4bf1b80fda78fe1434a
        row_1 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*(np.real(zeeman_matrix[0, :]) + 0.0))
        row_2 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*(np.real(zeeman_matrix[1, :]) + 0.0))
        row_3 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*(np.real(zeeman_matrix[2, :]) + 0.0))

        # Format the spin number, the isotope and the multiplicity columns
        # DIV: 38f3f5fd9424b6ce16075e
        spin_number = num2str(n + 1).ljust(5)
        isotope = spin_system['comp']['isotopes'][n].ljust(6)
        multiplicity = num2str(spin_system['comp']['mults'][n]).ljust(7)

        # Format the isotropic part and the two anisotropy norms
        iso_column = '{:+10.4e}'.format(float(np.real(iso)) + 0.0).ljust(13)
        rank1_column = '{:+10.4e}'.format(float(np.linalg.norm(rank1, 2))).ljust(13)
        rank2_column = '{:+10.4e}'.format(float(np.linalg.norm(rank2, 2))).ljust(13)

        # Do the printing
        report(spin_system, spin_number + isotope + multiplicity + row_1)
        report(spin_system, '                  ' + row_2 + '    ' + iso_column + rank1_column + rank2_column)
        report(spin_system, '                  ' + row_3)

        # Print the break line
        if n < nspins - 1:
            report(spin_system, ' ')

    # Close the table
    report(
        spin_system,
        '=======================================================================================================',
    )


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_zeeman inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
