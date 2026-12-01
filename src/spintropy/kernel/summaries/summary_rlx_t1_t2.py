"""
Prints T1 and T2 relaxation-rate summary for a
Spinach system.

Syntax:

    summary_rlx_t1_t2(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_rlx_t1_t2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_rlx_t1_t2.m

"""

from __future__ import annotations

import numpy as np

from spintropy import num2str, report


def summary_rlx_t1_t2(spin_system: dict, header: str) -> None:
    """Prints the T1 and T2 relaxation-rate summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the relaxation-rate table
    report(spin_system, header)
    report(spin_system, '========================================')
    report(spin_system, 'N    Spin        R1             R2      ')
    report(spin_system, '----------------------------------------')

    # Loop over the spins of the system
    nspins = spin_system['comp']['nspins']
    for n in range(nspins):
        # Number the spin from one and pad it out to three columns
        spin_number = num2str(n + 1).ljust(3)

        # Centre the isotope name with the odd blank on its right, where
        # str.center would put it on the left
        # DIV: a49a74e6ecf7f783f09bb2
        isotope = spin_system['comp']['isotopes'][n]
        blank_count = max(0, 5 - len(isotope))
        isotope_column = ' ' * (blank_count // 2) + isotope + ' ' * (blank_count - blank_count // 2)

        # Format the two rates, one entry per spin of the lists create() stores
        r1_column = _rate_text(spin_system['rlx']['r1_rates'][n])
        r2_column = _rate_text(spin_system['rlx']['r2_rates'][n])

        # An unlabelled spin holds None, which contributes nothing to the row
        # DIV: c1145511b0154497fa03a6
        label = spin_system['comp']['labels'][n]
        if label is None:
            label = ''

        # Do the printing
        report(spin_system, spin_number + ' ' + isotope_column + '  ' + r1_column + '  ' + r2_column + '  ' + label)

    # Close the table
    report(spin_system, '========================================')


def _rate_text(rate: object) -> str:
    """Formats a scalar, tensor, or function-handle relaxation rate."""

    # A number or a numeric array is numeric; a bool, a string and a callable are not
    is_numeric = (isinstance(rate, (int, float, complex, np.number)) and not isinstance(rate, bool)) or (
        isinstance(rate, np.ndarray) and np.issubdtype(rate.dtype, np.number)
    )

    # A scalar is any size-one value, whatever its number of dimensions
    if is_numeric and np.size(rate) == 1:
        # Adding zero clears a negative zero, and a rate whose imaginary part is
        # zero prints as real, without the trailing blanks of the format specifier
        # DIV: 706a1ea3ed924c76639ae4
        value = 0.0 + complex(np.asarray(rate).reshape(-1)[0])
        real_text = '{:+0.5e}'.format(value.real)
        if value.imag == 0.0:
            return real_text

        # A complex rate prints both parts with the same specifier, the
        # imaginary field carrying its own sign and an i
        return real_text + '{:+0.5e}'.format(value.imag) + 'i'

    # A numeric non-scalar is the 3x3 relaxation-rate tensor
    if is_numeric:
        return 'anisotropic    '

    # Anything else is the orientation-dependent function handle
    return 'orientation    '


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_rlx_t1_t2 inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
