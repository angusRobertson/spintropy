"""
Prints atomic coordinate summary for a Spinach
system.

Syntax:

    summary_coordinates(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_coordinates.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_coordinates.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report


def summary_coordinates(spin_system: dict, header: str) -> None:
    """Prints the atomic coordinate summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the coordinate table
    report(spin_system, header)
    report(spin_system, '======================================')
    report(spin_system, 'N    Spin     X         Y         Z   ')
    report(spin_system, '--------------------------------------')

    # Loop over the spins of the system
    nspins = spin_system['comp']['nspins']
    for n in range(nspins):
        # Spin number, left-justified in a field of at least three characters
        spin_number = str(n + 1).ljust(3)

        # Isotope, centred in a field of at least five characters with the
        # odd blank going to the right of the text
        # DIV: 509761cdf9e15ab408a2fc
        isotope = spin_system['comp']['isotopes'][n]
        padding = max(0, 5 - len(isotope))
        isotope = ' ' * (padding // 2) + isotope + ' ' * (padding - padding // 2)

        # Coordinates of this spin in Angstroms, absent for a spin that has none
        # DIV: 88a0a488869e6052b266c1
        coords = spin_system['inter']['coordinates'][n]
        coords = np.zeros(0) if coords is None else np.asarray(coords).ravel()

        # num2str narrows a complex array whose imaginary part is zero and clears a negative zero
        if np.iscomplexobj(coords) and np.all(coords.imag == 0):
            coords = coords.real
        coords = 0.0 + coords

        # Format every coordinate with the same specifier, right-justify each one
        # to the width of the widest, and trim the result
        # DIV: 9638dfc2820ee2ad89c569
        cells = ['{:+5.3f}    '.format(value) for value in coords]
        field_width = max((len(cell) for cell in cells), default=0)
        coordinates = ''.join(cell.strip().rjust(field_width) for cell in cells).strip()

        # A spin with no text label contributes nothing to the end of the row
        # DIV: abddd6d2b520849d7b0c8c
        label = spin_system['comp']['labels'][n]
        if label is None:
            label = ''

        # Print the row for this spin
        report(spin_system, spin_number + ' ' + isotope + '  ' + coordinates + '  ' + label)

    # Close the table
    report(spin_system, '======================================')


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_coordinates inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
