"""
Prints chemical subsystem and exchange summary for a
Spinach system.

Syntax:

    summary_chemistry(spin_system)

Parameters:

    spin_system  - Spinach spin system description object

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_chemistry.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_chemistry.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import num2str, report


def summary_chemistry(spin_system: dict) -> None:
    """Prints the chemical subsystem and exchange rate summary."""

    # Check consistency
    _grumble(spin_system)

    # Report multiple chemical subsystems
    parts = spin_system['chem']['parts']
    if len(parts) > 1:
        # Report spin system partitioning, numbering the subsystems and their spins from one
        # DIV: 189fc3ee26e77ef58bcfa8
        for n in range(len(parts)):
            # Format the spins as a row, whatever the orientation of the entry
            # DIV: e0c622561ed2679076ec91
            spins = [int(k) + 1 for k in np.asarray(parts[n]).ravel(order='F')]
            report(spin_system, 'chemical subsystem ' + num2str(n + 1) + ' contains spins: ' + num2str(spins))

        # Report first-order reaction rates
        if 'rates' in spin_system['chem']:
            report(spin_system, 'inter-subsystem reaction rates:')
            report(spin_system, '===============================')
            report(spin_system, ' N(from)   N(to)    Rate(Hz)   ')
            report(spin_system, '-------------------------------')
            triples = _find_column_major(_drop_diagonal(spin_system['chem']['rates']))
            for n in range(len(triples)):
                rows_n, cols_n, vals_n = triples[n]
                report(spin_system, _rate_row(cols_n, rows_n, vals_n))
            report(spin_system, '===============================')

    # Report flux rates if specified
    if 'flux_rate' in spin_system['chem']:
        triples = _find_column_major(spin_system['chem']['flux_rate'])
        if len(triples) > 0:
            report(spin_system, 'point-to-point flux rates:')
            report(spin_system, '===============================')
            report(spin_system, ' N(from)   N(to)    Rate(Hz)   ')
            report(spin_system, '-------------------------------')
            for n in range(len(triples)):
                rows_n, cols_n, vals_n = triples[n]
                report(spin_system, _rate_row(rows_n, cols_n, vals_n))


def _find_column_major(matrix: Any) -> list[tuple[int, int, Any]]:
    """Row, column and value triples of the nonzero entries, in column-major order."""

    # An absent matrix, which create() stores as None, has no entries
    # DIV: 0baadd13673704a0fbcfa6
    if matrix is None:
        return []

    # A sparse matrix is never densified; tocoo() promises no order, so the triples
    # are sorted by column and then by row, and explicitly stored zeros are dropped
    # DIV: b495acd672a241d8acf38f
    if sps.issparse(matrix):
        coo = matrix.tocoo()
        triples = [(int(r), int(c), v) for r, c, v in zip(coo.row, coo.col, coo.data) if v != 0]
        triples.sort(key=lambda triple: (triple[1], triple[0]))
        return triples

    # A dense matrix is walked through its transpose, because np.nonzero walks row-major
    # DIV: edba836104f06b13d272c4
    dense = np.atleast_2d(np.asarray(matrix))
    cols, rows = np.nonzero(dense.T)
    return [(int(r), int(c), dense[r, c]) for r, c in zip(rows, cols)]


def _drop_diagonal(matrix: Any) -> Any:
    """The matrix with its diagonal, the outflow terms, removed."""

    # An absent matrix, which create() stores as None, stays absent
    # DIV: c38a493d90765311b90986
    if matrix is None:
        return None

    # A sparse rate matrix is never densified; the explicit zeros left on
    # the diagonal are dropped by _find_column_major
    if sps.issparse(matrix):
        return matrix - sps.diags(matrix.diagonal(), offsets=0, shape=matrix.shape, dtype=matrix.dtype)

    dense = np.atleast_2d(np.asarray(matrix))
    return dense - np.diag(np.diag(dense))


def _rate_row(from_index: int, to_index: int, value: Any) -> str:
    """One line of the reaction rate or flux rate table.

    The caller decides which index is the source: the reaction table passes
    the column index then the row index, the flux table the row then the column.
    """

    # Number the chemical subsystems from one, and pad each index to three characters
    from_column = num2str(from_index + 1).ljust(3)
    to_column = num2str(to_index + 1).ljust(3)

    # Format the rate with an explicit format specifier, taking the real part first
    # DIV: ded30115047893b37590d8
    rate_column = '{:+0.3e}'.format(float(np.real(value)))

    # Assemble the row from runs of one, seven and six spaces
    return ' ' + from_column + '       ' + to_column + '      ' + rate_column


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for summary_chemistry inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
