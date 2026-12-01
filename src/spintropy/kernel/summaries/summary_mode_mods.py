"""
Prints the summary of spin Hamiltonian modulation by
bosonic mode coordinates: derivatives of spin-spin coupling tensors and
of effective local fields with respect to dimensionless mode displacement
coordinates.

Syntax:

    summary_mode_mods(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_mode_mods.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_mode_mods.m

"""

from __future__ import annotations

from typing import Any

import numpy as np

from spintropy import report, num2str


def summary_mode_mods(spin_system: dict, header: str) -> None:
    """Prints the summary of spin Hamiltonian modulation by bosonic modes."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the summary table
    report(spin_system, header)
    report(spin_system, '=============================================================')
    report(spin_system, 'Mode A  Mode B  Order  Modulation target    Norm, Hz        ')
    report(spin_system, '-------------------------------------------------------------')

    # Print coupling tensor derivatives
    for row, col in _find_nonempty(spin_system['inter']['modes']['coupling_mod']):
        deriv_orders = spin_system['inter']['modes']['coupling_mod'][row][col]
        for m in range(len(deriv_orders)):
            if not _is_empty(deriv_orders[m]):
                for spr, spc in _find_nonempty(deriv_orders[m]):
                    target = 'coupling {' + num2str(spr + 1) + ',' + num2str(spc + 1) + '}'
                    block = np.asarray(deriv_orders[m][spr][spc])
                    norm_hz = float(np.linalg.norm(block, 'fro')) / (2 * np.pi)
                    report(spin_system, _table_row(row, col, m, target, norm_hz))

    # Print effective field derivatives
    for row, col in _find_nonempty(spin_system['inter']['modes']['zeeman_mod']):
        deriv_orders = spin_system['inter']['modes']['zeeman_mod'][row][col]
        for m in range(len(deriv_orders)):
            if not _is_empty(deriv_orders[m]):
                for spr in _find_nonempty_flat(deriv_orders[m]):
                    target = 'field, spin ' + num2str(spr + 1)
                    block = np.asarray(deriv_orders[m][spr])
                    norm_hz = float(np.linalg.norm(block, 2)) / (2 * np.pi)
                    report(spin_system, _table_row(row, col, m, target, norm_hz))

    # Close the table
    report(spin_system, '=============================================================')


def _table_row(mode_a: int, mode_b: int, order: int, target: str, norm_hz: float) -> str:
    """One line of the modulation table, in column widths of 8, 8, 7 and 21."""

    # Number the modes and the derivative orders from one
    # DIV: 749c4214dfbcc2dace7592
    mode_a_column = num2str(mode_a + 1).ljust(8)
    mode_b_column = num2str(mode_b + 1).ljust(8)
    order_column = num2str(order + 1).ljust(7)

    # Format the norm with an explicit format specifier, which num2str() refuses
    # DIV: 975fee78c166471c16a52d
    return mode_a_column + mode_b_column + order_column + target.ljust(21) + f'{norm_hz:+10.4e}'


def _find_nonempty(cells: Any) -> list[tuple[int, int]]:
    """Row and column index pairs of the non-empty entries, in column-major order."""

    # Walk the grid column-major: one non-empty entry is one printed line, so
    # the order is observable here
    # DIV: ab5c9c1bf0258bcf69f899
    grid = [[not _is_empty(entry) for entry in row] for row in cells]
    ncols = len(grid[0]) if grid else 0
    return [(r, c) for c in range(ncols) for r in range(len(grid)) if grid[r][c]]


def _find_nonempty_flat(cells: Any) -> list[int]:
    """Indices of the non-empty entries of a list holding one entry per spin."""

    return [p for p, entry in enumerate(cells) if not _is_empty(entry)]


def _is_empty(value: Any) -> bool:
    """True for an empty entry of a bosonic mode list: None, an empty list or tuple, or a zero-size array."""

    # create() stores None in an unassigned slot, and a derivative block is a
    # container of blocks that numpy must not be asked to coerce
    # DIV: 10aaef6b4286e2bf29f6c6
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return bool(np.size(value) == 0)


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_mode_mods inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
