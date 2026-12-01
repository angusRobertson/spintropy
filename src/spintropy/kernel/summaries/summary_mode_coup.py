"""
Prints bosonic mode coupling summary for a Spinach
system. This covers mode-mode exchange couplings, cross-Kerr couplings,
spin-mode exchange couplings, longitudinal and radiation pressure
couplings, and dispersive couplings.

Syntax:

    summary_mode_coup(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_mode_coup.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_mode_coup.m

"""

from __future__ import annotations

from typing import Any

import numpy as np

from spintropy import num2str, report


def summary_mode_coup(spin_system: dict, header: str) -> None:
    """Prints the bosonic mode coupling summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the summary table
    report(spin_system, header)
    report(spin_system, '====================================================')
    report(spin_system, 'Prt A   Prt B   Coupling type       Amplitude, Hz   ')
    report(spin_system, '----------------------------------------------------')

    # The four mode coupling lists, bound once
    # DIV: 0dc2b31a2450ebbc675568
    modes = spin_system['inter']['modes']

    # Print exchange couplings
    rows, cols = _find_nonempty(modes['exchange'])
    for n in range(len(rows)):
        report(spin_system, _coupling_row(rows[n], cols[n], 'exchange', modes['exchange'][rows[n]][cols[n]]))

    # Print cross-Kerr couplings
    rows, cols = _find_nonempty(modes['kerr'])
    for n in range(len(rows)):
        report(spin_system, _coupling_row(rows[n], cols[n], 'cross-Kerr', modes['kerr'][rows[n]][cols[n]]))

    # Print longitudinal and radiation pressure couplings
    rows, cols = _find_nonempty(modes['longitudinal'])
    for n in range(len(rows)):
        partners = (spin_system['comp']['types'][rows[n]], spin_system['comp']['types'][cols[n]])
        if all(kind in ('C', 'V', 'T') for kind in partners):
            coup_name = 'radiation pressure'

        else:
            coup_name = 'longitudinal'

        report(spin_system, _coupling_row(rows[n], cols[n], coup_name, modes['longitudinal'][rows[n]][cols[n]]))

    # Print dispersive couplings
    rows, cols = _find_nonempty(modes['dispersive'])
    for n in range(len(rows)):
        report(spin_system, _coupling_row(rows[n], cols[n], 'dispersive', modes['dispersive'][rows[n]][cols[n]]))

    # Close the table
    report(spin_system, '====================================================')


def _find_nonempty(cells: list) -> tuple[list[int], list[int]]:
    """Row and column indices of the non-empty entries, in column-major order."""

    # Walk the grid column-major, so the column index is the outer loop
    # DIV: 58a1538b4dfc5a2ddc6943
    nrows = len(cells)
    ncols = len(cells[0]) if nrows > 0 else 0
    rows: list[int] = []
    cols: list[int] = []
    for col in range(ncols):
        for row in range(nrows):
            if not _cell_empty(cells[row][col]):
                rows.append(row)
                cols.append(col)

    return rows, cols


def _cell_empty(value: object) -> bool:
    """True for an empty element of a bosonic mode coupling list: None or a zero-size array."""

    # create() stores None in an unassigned slot, and an input deck can leave a
    # zero-size array in the same slot
    # DIV: c83acd91b1f1ab336b930e
    return value is None or np.size(value) == 0


def _coupling_row(row: int, col: int, coup_name: str, value: Any) -> str:
    """One line of the bosonic mode coupling table, in Hz."""

    # Format the two particle index columns, numbering the particles from one
    # DIV: 2472253d6d17cf5497a25c
    prt_a = num2str(row + 1).ljust(8)
    prt_b = num2str(col + 1).ljust(8)

    # The amplitude column in Hz, from the rad/s figure the spin system stores
    # DIV: 30f24b696a11df403b1d4b
    amplitude = f'{float(np.real(value / (2 * np.pi))):+10.4e}'

    # Assemble the row from the two width-8 and one width-20 columns
    return prt_a + prt_b + coup_name.ljust(20) + amplitude


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_mode_coup inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
