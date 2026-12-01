"""
Prints Weizmann DNP relaxation-rate summary for a
Spinach system.

Syntax:

    summary_rlx_weiz(spin_system)

Parameters:

    spin_system  - Spinach spin system description object

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_rlx_weiz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_rlx_weiz.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import num2str, report


def summary_rlx_weiz(spin_system: dict) -> None:
    """Prints the Weizmann DNP relaxation-rate table."""

    # Check consistency
    _grumble(spin_system)

    # Print the relaxation-rate table
    report(spin_system, ' ')
    report(spin_system, '==== Weizmann DNP relaxation theory ====')

    # The four single-number rates
    report(spin_system, 'Electron R1: ' + num2str(spin_system['rlx']['weiz_r1e']) + ' Hz')
    report(spin_system, 'Electron R2: ' + num2str(spin_system['rlx']['weiz_r2e']) + ' Hz')
    report(spin_system, 'Nuclear R1:  ' + num2str(spin_system['rlx']['weiz_r1n']) + ' Hz')
    report(spin_system, 'Nuclear R2:  ' + num2str(spin_system['rlx']['weiz_r2n']) + ' Hz')

    # Print every stored inter-nuclear dipolar R1 rate
    rows, cols, vals = _find_column_major(spin_system['rlx']['weiz_r1d'])
    for n in range(vals.size):
        report(
            spin_system,
            'Inter-nuclear dipolar R1('
            + num2str(int(rows[n]) + 1)
            + ','
            + num2str(int(cols[n]) + 1)
            + '): '
            + num2str(vals[n])
            + ' Hz',
        )

    # Print every stored inter-nuclear dipolar R2 rate
    rows, cols, vals = _find_column_major(spin_system['rlx']['weiz_r2d'])
    for n in range(vals.size):
        report(
            spin_system,
            'Inter-nuclear dipolar R2('
            + num2str(int(rows[n]) + 1)
            + ','
            + num2str(int(cols[n]) + 1)
            + '): '
            + num2str(vals[n])
            + ' Hz',
        )

    # Close the table
    report(spin_system, '========================================')


def _find_column_major(matrix: np.ndarray | sps.spmatrix | list | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices, column indices and values of the nonzero entries of a matrix.

    Indices come back zero-based, and the three arrays are ordered
    column-major - down each column in turn.

    Parameters
    ----------
    matrix : np.ndarray or sps.spmatrix or list or None
        The matrix to scan. None stands for an absent matrix and yields
        three empty results.

    Returns
    -------
    rows : np.ndarray
        Zero-based row indices of the nonzero entries.

    cols : np.ndarray
        Zero-based column indices of the nonzero entries.

    vals : np.ndarray
        The nonzero values themselves.
    """

    # An absent matrix has no nonzero entries
    # DIV: 2dd3cca3c554245f86dffb
    if matrix is None:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)

    # A sparse matrix may carry explicitly stored zeros, which are not reported
    if sps.issparse(matrix):
        coo = matrix.tocoo()
        rows = np.asarray(coo.row)
        cols = np.asarray(coo.col)
        vals = np.asarray(coo.data)
        nonzero = vals != 0
        rows, cols, vals = rows[nonzero], cols[nonzero], vals[nonzero]

    # A dense matrix is scanned directly, a scalar being read as a 1x1 matrix
    else:
        dense = np.atleast_2d(np.asarray(matrix))
        rows, cols = np.nonzero(dense)
        vals = dense[rows, cols]

    # Impose column-major order, the sort being stable
    order = np.lexsort((rows, cols))
    return rows[order], cols[order], vals[order]


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for summary_rlx_weiz inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
