"""
Prints bosonic mode parameter summary for a Spinach
system.

Syntax:

    summary_modes(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_modes.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_modes.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report, num2str

# The type letters the table prints a word for, and the words themselves
_MODE_TYPE_WORDS = {'C': 'cavity', 'V': 'phonon', 'T': 'transmon'}


def summary_modes(spin_system: dict, header: str) -> None:
    """Prints the bosonic mode parameter summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the summary table
    report(spin_system, header)
    report(spin_system, '==========================================================================================')
    report(spin_system, '#    Mode  Type      Levels  Freq, Hz      Anharm, Hz    Damping, Hz   Dephasing, Hz     ')
    report(spin_system, '------------------------------------------------------------------------------------------')

    # Loop over the particles of the system
    for n in range(spin_system['comp']['nspins']):
        if spin_system['comp']['types'][n] in ('C', 'V', 'T'):
            # Translate the type letter into a word
            type_word = _MODE_TYPE_WORDS[spin_system['comp']['types'][n]]

            # The four mode rate arrays, all indexed by particle number
            modes = spin_system['inter']['modes']

            # Convert the four rates to Hz, taking the real part and clearing a negative zero
            # DIV: f0f74603fa3f23e3027423
            freq_hz = 0.0 + float(np.real(modes['frqs'][n] / (2 * np.pi)))
            anharm_hz = 0.0 + float(np.real(modes['anharms'][n] / (2 * np.pi)))
            damp_hz = 0.0 + float(np.real(modes['damp'][n] / (2 * np.pi)))
            dephase_hz = 0.0 + float(np.real(modes['dephase'][n] / (2 * np.pi)))

            # Format the mode number column, numbering the particles from one
            # DIV: 9082c0312eebe7fe56a59b
            mode_number = num2str(n + 1).ljust(5)

            # Do the printing in Hz
            report(
                spin_system,
                mode_number
                + spin_system['comp']['isotopes'][n].ljust(6)
                + type_word.ljust(10)
                + num2str(spin_system['comp']['mults'][n]).ljust(8)
                + f'{freq_hz:+10.4e}'.ljust(14)
                + f'{anharm_hz:+10.4e}'.ljust(14)
                + f'{damp_hz:+10.4e}'.ljust(14)
                + f'{dephase_hz:+10.4e}'.ljust(14),
            )

    # Close the table
    report(spin_system, '==========================================================================================')


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_modes inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
