"""
Prints periodic boundary condition vector summary for
a Spinach system.

Syntax:

    summary_pbc(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_pbc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_pbc.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report


def summary_pbc(spin_system: dict, header: str) -> None:
    """Prints the periodic boundary condition translation vector table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the vector table
    report(spin_system, header)
    report(spin_system, '===============================')
    report(spin_system, '     X         Y         Z     ')
    report(spin_system, '-------------------------------')

    # A lattice with no translation vectors holds an empty list or None
    # DIV: ff353d7304b78827bb5c8e
    pbc_vectors = spin_system['inter']['pbc']
    if pbc_vectors is None:
        pbc_vectors = []

    # Loop over the translation vectors of the lattice
    for n in range(len(pbc_vectors)):
        # Read the components in column-major order; a negative zero is
        # cleared before formatting
        # DIV: 601b3001e62c8ef005dacd
        components = np.asarray(pbc_vectors[n]).ravel(order='F')

        # A complex vector whose imaginary part is zero is narrowed to real, as num2str narrows it
        if np.iscomplexobj(components) and np.all(components.imag == 0):
            components = components.real
        components = 0.0 + components

        # Trim each formatted component, so that the three trailing spaces of
        # '%+5.3f   ' never reach the output
        # DIV: c42f5ae10e265db5231dc9
        field_x = '{:+5.3f}   '.format(components[0]).strip().ljust(10)
        field_y = '{:+5.3f}   '.format(components[1]).strip().ljust(10)
        field_z = '{:+5.3f}   '.format(components[2]).strip().ljust(10)

        # Do the printing
        report(spin_system, '   ' + field_x + field_y + field_z)

    # Close the table
    report(spin_system, '===============================')


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_pbc inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
