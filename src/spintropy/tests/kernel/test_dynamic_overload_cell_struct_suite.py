"""
Tests dynamic dispatch of cheap cell, struct, and double overloads. Syntax:

    test_dynamic_overload_cell_struct_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises object-operation dispatch for cell arithmetic,
cell multiplication, cell utility overloads, recursive structure
arithmetic, and the double inflate no-op.

Translated from test_dynamic_overload_cell_struct_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.blkdiag import blkdiag as cell_blkdiag
from spintropy.kernel.overloads.cell.complex import make_complex as cell_make_complex
from spintropy.kernel.overloads.cell.inflate import inflate as cell_inflate
from spintropy.kernel.overloads.cell.minus import minus as cell_minus
from spintropy.kernel.overloads.cell.mtimes import mtimes as cell_mtimes
from spintropy.kernel.overloads.cell.plus import plus as cell_plus
from spintropy.kernel.overloads.cell.times import times as cell_times
from spintropy.kernel.overloads.cell.totsum import totsum as cell_totsum
from spintropy.kernel.overloads.double.inflate import inflate as double_inflate
from spintropy.kernel.overloads.struct.mtimes import mtimes as struct_mtimes
from spintropy.kernel.overloads.struct.plus import plus as struct_plus
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_dynamic_overload_cell_struct_suite():
    """Cell, struct, and double overloads must match explicit dense references on small deterministic objects."""

    # Build deterministic matrix operands
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 5.0], [-1.0, 2.0]])
    C = np.array([[2.0, -3.0], [4.0, 1.0]])
    D = np.array([[-2.0, 0.0], [5.0, 3.0]])
    cell_a = [A, B]
    cell_b = [C, D]

    # Exercise cell plus and minus through operator dispatch
    # DIV: 29461a7ad4d379ed5c83e2
    cell_c = cell_plus(cell_a, cell_b)
    test_close('cell plus first element', cell_c[0], A + C, 1e-15, 1e-15, 'cell plus must add corresponding cells')
    test_close('cell plus second element', cell_c[1], B + D, 1e-15, 1e-15, 'cell plus must add corresponding cells')
    cell_c = cell_minus(cell_a, cell_b)
    test_close(
        'cell minus first element', cell_c[0], A - C, 1e-15, 1e-15, 'cell minus must subtract corresponding cells'
    )
    test_close(
        'cell minus second element', cell_c[1], B - D, 1e-15, 1e-15, 'cell minus must subtract corresponding cells'
    )

    # Exercise numeric-cell plus and minus dispatch
    cell_c = cell_plus(10, cell_a)
    test_close('cell left numeric plus', cell_c[0], 10 + A, 1e-15, 1e-15, 'numeric left plus must add to each cell')
    cell_c = cell_minus(cell_a, 3)
    test_close(
        'cell right numeric minus', cell_c[1], B - 3, 1e-15, 1e-15, 'numeric right minus must subtract from each cell'
    )
    cell_c = cell_minus(7, cell_a)
    test_close(
        'cell left numeric minus',
        cell_c[0],
        7 - A,
        1e-15,
        1e-15,
        'numeric left minus must subtract each cell from the scalar',
    )

    # Exercise direct method-name dispatch for coverage tracking
    cell_c = cell_plus(cell_a, cell_b)
    test_close('cell direct plus', cell_c[0], A + C, 1e-15, 1e-15, 'direct plus() must dispatch to the cell overload')
    cell_c = cell_minus(cell_a, cell_b)
    test_close('cell direct minus', cell_c[1], B - D, 1e-15, 1e-15, 'direct minus() must dispatch to the cell overload')

    # Exercise cell times and mtimes dispatch
    weights = np.array([2.0, 3.0])
    cell_c = cell_times(cell_a, weights)
    test_close('cell right array times', cell_c[1], 3 * B, 1e-15, 1e-15, 'right array times must scale matching cells')
    cell_c = cell_times(weights, cell_a)
    test_close('cell left array times', cell_c[0], 2 * A, 1e-15, 1e-15, 'left array times must scale matching cells')
    R = np.array([[2.0, 1.0], [0.0, -1.0]])
    cell_c = cell_mtimes(cell_a, R)
    test_close('cell right mtimes', cell_c[0], A @ R, 1e-15, 1e-15, 'cell mtimes must right-multiply every cell')
    cell_c = cell_mtimes(R, cell_a)
    test_close('cell left mtimes', cell_c[1], R @ B, 1e-15, 1e-15, 'cell mtimes must left-multiply every cell')
    cell_c = cell_times(cell_a, weights)
    test_close('cell direct times', cell_c[0], 2 * A, 1e-15, 1e-15, 'direct times() must dispatch to the cell overload')
    cell_c = cell_mtimes(cell_a, R)
    test_close(
        'cell direct mtimes', cell_c[1], B @ R, 1e-15, 1e-15, 'direct mtimes() must dispatch to the cell overload'
    )

    # Exercise cell utility overloads through real objects
    cell_sparse = [sps.csc_matrix(A), sps.csc_matrix(B)]
    test_close(
        'cell totsum',
        cell_totsum(cell_sparse),
        sps.csc_matrix(A + B),
        1e-15,
        1e-15,
        'totsum must add all cell entries',
    )
    cell_complex = cell_make_complex(cell_a)
    test_close(
        'cell complex',
        cell_complex[0],
        A.astype(complex),
        1e-15,
        1e-15,
        'complex must apply to each cell entry',
    )
    cell_inflated = cell_inflate(cell_a)
    test_close(
        'cell inflate', cell_inflated[1], B, 1e-15, 1e-15, 'inflating numeric cell entries must leave them unchanged'
    )
    # DIV: c7124fd530ef4239d4bbad
    cell_block = cell_blkdiag([[A]], [[B]])
    test_close(
        'cell blkdiag upper block',
        cell_block[0][0],
        A,
        1e-15,
        1e-15,
        'cell blkdiag must keep the upper diagonal block',
    )
    test_close(
        'cell blkdiag lower block',
        cell_block[1][1],
        B,
        1e-15,
        1e-15,
        'cell blkdiag must keep the lower diagonal block',
    )
    if (not _is_empty_cell(cell_block[0][1])) or (not _is_empty_cell(cell_block[1][0])):
        raise RuntimeError('FAILED: cell blkdiag off-diagonal cells must be empty.')

    # Exercise recursive structure arithmetic
    struct_a = {'alpha': np.array([[1.0], [2.0]])}
    struct_a['beta'] = {'gamma': np.array([[3.0, 4.0]])}
    struct_a['beta']['delta'] = [A, B]
    struct_b = {'alpha': np.array([[5.0], [6.0]])}
    struct_b['beta'] = {'gamma': np.array([[7.0, 8.0]])}
    struct_b['beta']['delta'] = [C, D]
    struct_c = struct_plus(struct_a, struct_b)
    test_close(
        'struct plus top field',
        struct_c['alpha'],
        np.array([[6.0], [8.0]]),
        1e-15,
        1e-15,
        'struct plus must recurse into top-level numeric fields',
    )
    test_close(
        'struct plus nested field',
        struct_c['beta']['gamma'],
        np.array([[10.0, 12.0]]),
        1e-15,
        1e-15,
        'struct plus must recurse into nested numeric fields',
    )
    test_close(
        'struct plus nested cell',
        struct_c['beta']['delta'][0],
        A + C,
        1e-15,
        1e-15,
        'struct plus must delegate nested cell arithmetic',
    )
    struct_d = struct_mtimes(2, struct_a)
    test_close(
        'struct mtimes top field',
        struct_d['alpha'],
        2 * struct_a['alpha'],
        1e-15,
        1e-15,
        'struct mtimes must recurse into top-level numeric fields',
    )
    test_close(
        'struct mtimes nested cell',
        struct_d['beta']['delta'][1],
        2 * B,
        1e-15,
        1e-15,
        'struct mtimes must delegate nested cell multiplication',
    )
    struct_c = struct_plus(struct_a, struct_b)
    test_close(
        'struct direct plus',
        struct_c['beta']['gamma'],
        np.array([[10.0, 12.0]]),
        1e-15,
        1e-15,
        'direct plus() must dispatch to the struct overload',
    )
    struct_d = struct_mtimes(2, struct_a)
    test_close(
        'struct direct mtimes',
        struct_d['beta']['delta'][0],
        2 * A,
        1e-15,
        1e-15,
        'direct mtimes() must dispatch to the struct overload',
    )

    # Exercise the double inflate no-op dispatch
    test_close(
        'double inflate no-op',
        double_inflate(A),
        A,
        1e-15,
        1e-15,
        'double inflate must leave dense numeric arrays unchanged',
    )


def _is_empty_cell(entry: object) -> bool:
    """Return True for an empty slot of a nested-list block matrix.

    DIV: c7124fd530ef4239d4bbad
    """

    # blkdiag fills unwritten slots with None
    if entry is None:
        return True

    # A sparse matrix carries its own extent rather than a numpy size
    if sps.issparse(entry):
        return bool(int(np.prod(entry.shape)) == 0)

    # Everything else is empty when numpy counts no elements
    return bool(np.asarray(entry).size == 0)
