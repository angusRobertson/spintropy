"""
Prints Lindblad relaxation-rate summary for a
Spinach system.

Syntax:

    summary_rlx_lindblad(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_rlx_lindblad.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_rlx_lindblad.m

"""

from __future__ import annotations

from spintropy import num2str, report


def summary_rlx_lindblad(spin_system: dict, header: str) -> None:
    """Prints the Lindblad relaxation-rate summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the relaxation-rate table
    report(spin_system, header)
    report(spin_system, '========================================')
    report(spin_system, 'N    Spin        R1             R2      ')
    report(spin_system, '----------------------------------------')

    # Loop over the spins of the system
    for n in range(spin_system['comp']['nspins']):
        # Number the spin from one and pad it to three characters
        # DIV: c63209ba2a85b0713b8ab4
        spin_number = num2str(n + 1).ljust(3)

        # Pad the isotope name to five characters and centre it with the odd
        # blank on the right, which is not the rule str.center follows
        # DIV: 65e22643eaf7f0b5185f49
        isotope = _strjust_center(spin_system['comp']['isotopes'][n], 5)

        # Format the two rates with no trailing blanks, clearing a negative zero
        # DIV: bc5e0e050d97fa6dfc5fad
        r1_rate = '{:+0.5e}'.format(0.0 + float(spin_system['rlx']['lind_r1_rates'][n]))
        r2_rate = '{:+0.5e}'.format(0.0 + float(spin_system['rlx']['lind_r2_rates'][n]))

        # An unassigned label, stored as None, contributes nothing to the row
        # DIV: f45c27f5d5ebde45b63c5c
        label = spin_system['comp']['labels'][n]
        if label is None:
            label = ''

        # Do the printing
        report(spin_system, spin_number + ' ' + isotope + '  ' + r1_rate + '  ' + r2_rate + '  ' + label)

    # Close the table
    report(spin_system, '========================================')


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_rlx_lindblad inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')


def _strjust_center(text: str, width: int) -> str:
    """Centres text in a blank-padded field.

    The text is padded with blanks to the field width, the blanks at the
    two ends are counted, and the non-blank characters move right by
    floor((trailing - leading) / 2) into a row of blanks of the same width.

    Parameters
    ----------
    text : str
        The text to centre; returned unchanged when it is at least as
        long as the field.

    width : int
        Width of the field before justification.
    """

    # Pad the text to the field width, adding nothing when it is already as long
    padded = text + ' ' * max(0, width - len(text))

    # A row of nothing but pad characters is returned unshifted
    core = padded.strip(' ')
    if not core:
        return padded

    # Count the pad characters at each end of the row
    leading = len(padded) - len(padded.lstrip(' '))
    trailing = len(padded) - len(padded.rstrip(' '))

    # Move the non-pad characters into an otherwise blank row of the same width
    shifted = ' ' * (leading + (trailing - leading) // 2) + core
    return shifted + ' ' * (len(padded) - len(shifted))
