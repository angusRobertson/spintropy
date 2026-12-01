"""
Tests cheap overload arithmetic for cell, struct, RCV, and polyadic classes. Syntax:

    test_overload_arithmetic_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks elementwise cell overloads, recursive struct arithmetic,
RCV sparse storage operations, and small polyadic arithmetic against
explicit matrix references.

Translated from test_overload_arithmetic_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.kernel.overloads.cell.complex import make_complex as cell_make_complex
from spintropy.kernel.overloads.cell.inflate import inflate as cell_inflate
from spintropy.kernel.overloads.cell.minus import minus as cell_minus
from spintropy.kernel.overloads.cell.mtimes import mtimes as cell_mtimes
from spintropy.kernel.overloads.cell.plus import plus as cell_plus
from spintropy.kernel.overloads.cell.times import times as cell_times
from spintropy.kernel.overloads.cell.totsum import totsum as cell_totsum
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.kernel.overloads.polyadic.full import full as poly_full
from spintropy.kernel.overloads.polyadic.kron import kron as poly_kron
from spintropy.kernel.overloads.polyadic.nnz import nnz as poly_nnz
from spintropy.kernel.overloads.polyadic.size import size as poly_size
from spintropy.kernel.overloads.rcv.full import full as rcv_full
from spintropy.kernel.overloads.rcv.horzcat import horzcat as rcv_horzcat
from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.size import size as rcv_size
from spintropy.kernel.overloads.rcv.times import times as rcv_times
from spintropy.kernel.overloads.rcv.vertcat import vertcat as rcv_vertcat
from spintropy.kernel.overloads.struct.mtimes import mtimes as struct_mtimes
from spintropy.kernel.overloads.struct.plus import plus as struct_plus
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_overload_arithmetic_suite():
    """cell, struct, RCV, and polyadic overloads must match explicit matrix arithmetic on small examples."""

    # Define small cell-array operands
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 5.0], [-1.0, 2.0]])
    cell_a = [A, B]
    cell_b = [np.eye(2), np.ones((2, 2))]

    # Check cell addition and subtraction overloads
    # DIV: ab7f2125f23c3fc7fd0629
    cell_c = cell_plus(cell_a, cell_b)
    test_close(
        'cell plus first element',
        cell_c[0],
        A + np.eye(2),
        1e-15,
        1e-15,
        'cell plus adds corresponding cells element by element',
    )
    test_close(
        'cell plus second element',
        cell_c[1],
        B + np.ones((2, 2)),
        1e-15,
        1e-15,
        'cell plus adds corresponding cells element by element',
    )
    cell_c = cell_minus(cell_a, cell_b)
    test_close(
        'cell minus first element',
        cell_c[0],
        A - np.eye(2),
        1e-15,
        1e-15,
        'cell minus subtracts corresponding cells element by element',
    )
    cell_c = cell_plus(cell_a, 2)
    test_close(
        'cell scalar right plus',
        cell_c[0],
        cell_a[0] + 2,
        1e-15,
        1e-15,
        'adding a scalar on the right applies it to every cell',
    )
    cell_c = cell_plus(2, cell_a)
    test_close(
        'cell scalar left plus',
        cell_c[1],
        2 + cell_a[1],
        1e-15,
        1e-15,
        'adding a scalar on the left applies it to every cell',
    )

    # Check cell scalar-array and matrix multiplication overloads
    cell_c = cell_times(cell_a, np.array([2.0, 3.0]))
    test_close(
        'cell times right first element',
        cell_c[0],
        2 * A,
        1e-15,
        1e-15,
        'cell times multiplies each cell by the matching scalar',
    )
    test_close(
        'cell times right second element',
        cell_c[1],
        3 * B,
        1e-15,
        1e-15,
        'cell times multiplies each cell by the matching scalar',
    )
    cell_c = cell_times(np.array([2.0, 3.0]), cell_a)
    test_close(
        'cell times left second element',
        cell_c[1],
        3 * B,
        1e-15,
        1e-15,
        'left scalar-array times multiplies each cell by the matching scalar',
    )
    R = np.diag(np.array([2.0, 3.0]))
    cell_c = cell_mtimes(cell_a, R)
    test_close(
        'cell mtimes right',
        cell_c[0],
        A @ R,
        1e-15,
        1e-15,
        'cell mtimes on the right multiplies every cell from the right',
    )
    cell_c = cell_mtimes(R, cell_a)
    test_close(
        'cell mtimes left',
        cell_c[1],
        R @ B,
        1e-15,
        1e-15,
        'cell mtimes on the left multiplies every cell from the left',
    )

    # Check cell totals and inflation shorthand
    cell_sparse = [
        sps.csc_matrix(np.array([[1.0, 0.0], [0.0, 2.0]])),
        sps.csc_matrix(np.array([[0.0, 3.0], [4.0, 0.0]])),
    ]
    test_close(
        'cell totsum sparse',
        cell_totsum(cell_sparse),
        sps.csc_matrix(np.array([[1.0, 3.0], [4.0, 2.0]])),
        1e-15,
        1e-15,
        'totsum adds all cell entries and preserves sparse matrix arithmetic',
    )
    cell_inflated = cell_inflate(cell_a)
    test_close(
        'cell inflate first element',
        cell_inflated[0],
        A,
        1e-15,
        1e-15,
        'inflating a cell array of doubles leaves each numeric entry unchanged',
    )
    cell_complex = cell_make_complex(cell_a)
    test_close(
        'cell complex second element',
        cell_complex[1],
        B.astype(complex),
        1e-15,
        1e-15,
        'complex applied to a cell array applies complex to every cell',
    )

    # Check recursive struct addition and left multiplication
    s1 = {'alpha': np.array([[1.0], [2.0]])}
    s1['beta'] = {'gamma': np.array([[3.0, 4.0]])}
    s2 = {'alpha': np.array([[5.0], [6.0]])}
    s2['beta'] = {'gamma': np.array([[7.0, 8.0]])}
    s3 = struct_plus(s1, s2)
    test_close(
        'struct plus top field',
        s3['alpha'],
        np.array([[6.0], [8.0]]),
        1e-15,
        1e-15,
        'struct plus recursively adds matching numeric fields',
    )
    test_close(
        'struct plus nested field',
        s3['beta']['gamma'],
        np.array([[10.0, 12.0]]),
        1e-15,
        1e-15,
        'struct plus recursively adds matching nested numeric fields',
    )
    # KEEP: 3b39e33130e53b4e19bf74
    s4 = struct_mtimes(2, s1)
    test_close(
        'struct mtimes top field',
        s4['alpha'],
        np.array([[2.0], [4.0]]),
        1e-15,
        1e-15,
        'numeric left multiplication is applied recursively to struct fields',
    )
    test_close(
        'struct mtimes nested field',
        s4['beta']['gamma'],
        np.array([[6.0, 8.0]]),
        1e-15,
        1e-15,
        'numeric left multiplication is applied recursively to nested struct fields',
    )

    # Check RCV sparse storage and arithmetic against scipy sparse references
    S = sps.csc_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]))
    T = sps.csc_matrix(np.array([[0.0, 4.0, 0.0], [5.0, 0.0, 6.0]]))
    R1 = Rcv(S)
    R2 = Rcv(T)
    # DIV: 9a0f4a9c423ad05cd7afe2
    test_close(
        'rcv full',
        rcv_full(R1),
        S.toarray(),
        1e-15,
        1e-15,
        'full(rcv(S)) reconstructs the original sparse matrix',
    )
    test_close(
        'rcv plus rcv',
        rcv_full(R1 + R2),
        (S + T).toarray(),
        1e-15,
        1e-15,
        'RCV plus concatenates entries and sparse conversion sums duplicates',
    )
    test_close(
        'rcv plus sparse',
        rcv_full(R1 + T),
        (S + T).toarray(),
        1e-15,
        1e-15,
        'RCV plus Matlab sparse matches sparse addition',
    )
    test_close(
        'rcv minus',
        rcv_full(R1 - R2),
        (S - T).toarray(),
        1e-15,
        1e-15,
        'RCV minus matches sparse subtraction',
    )
    test_close(
        'rcv scalar mtimes',
        rcv_full(2 * R1),
        (2 * S).toarray(),
        1e-15,
        1e-15,
        'scalar-matrix RCV multiplication scales stored values',
    )
    # DIV: ab7f2125f23c3fc7fd0629
    test_close(
        'rcv scalar times',
        rcv_full(rcv_times(3, R1)),
        (3 * S).toarray(),
        1e-15,
        1e-15,
        'scalar-array RCV multiplication scales stored values',
    )
    test_close(
        'rcv rdivide',
        rcv_full(R1 / 2),
        (S / 2).toarray(),
        1e-15,
        1e-15,
        'RCV right division by a scalar scales stored values',
    )
    test_close(
        'rcv transpose',
        rcv_full(R1.T),
        S.T.toarray(),
        1e-15,
        1e-15,
        'RCV transpose swaps stored row and column indices',
    )
    C = sps.csc_matrix(np.array([[1.0 + 1.0j, 0.0], [0.0, 2.0 - 3.0j]]))
    test_close(
        'rcv ctranspose',
        rcv_full(Rcv(C).H),
        C.conj().T.toarray(),
        1e-15,
        1e-15,
        'RCV conjugate transpose swaps indices and conjugates values',
    )
    test_close(
        'rcv mtimes',
        (R1 @ Rcv(S.T)).toarray(),
        (S @ S.T).toarray(),
        1e-15,
        1e-15,
        'RCV matrix multiplication matches Matlab sparse multiplication',
    )
    test_close(
        'rcv horzcat',
        rcv_full(rcv_horzcat(R1, R2)),
        sps.hstack([S, T]).toarray(),
        1e-15,
        1e-15,
        'horizontal RCV concatenation shifts right-hand column indices',
    )
    test_close(
        'rcv vertcat',
        rcv_full(rcv_vertcat(R1, R2)),
        sps.vstack([S, T]).toarray(),
        1e-15,
        1e-15,
        'vertical RCV concatenation shifts lower row indices',
    )
    # DIV: 59822c67a089232d0bc6be
    test_close(
        'rcv size vector',
        np.array(rcv_size(R1), dtype=float),
        np.array([2.0, 3.0]),
        1e-15,
        1e-15,
        'RCV size reports the stored matrix dimensions',
    )

    # Check small polyadic arithmetic against opened Kronecker products
    P1 = np.array([[1.0, 2.0], [0.0, 3.0]])
    P2 = np.array([[2.0, -1.0], [4.0, 1.0]])
    P3 = np.array([[0.0, 1.0], [5.0, 2.0]])
    P4 = np.array([[3.0, 0.0], [-2.0, 1.0]])
    P = Polyadic([[P1, P2], [P3, P4]])
    P_ref = np.kron(P1, P2) + np.kron(P3, P4)
    test_close(
        'polyadic full',
        poly_full(P),
        P_ref,
        1e-14,
        1e-14,
        'full(polyadic) opens and sums all stored Kronecker products',
    )
    # DIV: 59822c67a089232d0bc6be
    test_close(
        'polyadic size',
        np.array(poly_size(P), dtype=float),
        np.array([4.0, 4.0]),
        1e-15,
        1e-15,
        'polyadic size is the product of core dimensions',
    )
    test_close(
        'polyadic nnz',
        poly_nnz(P),
        np.count_nonzero(P1) + np.count_nonzero(P2) + np.count_nonzero(P3) + np.count_nonzero(P4),
        1e-15,
        1e-15,
        'polyadic nnz counts non-zero entries stored in all cores',
    )
    # KEEP: e09aca18786cd61147442b
    test_close(
        'polyadic plus matrix',
        poly_full(P + sps.eye(4)),
        P_ref + np.eye(4),
        1e-14,
        1e-14,
        'polyadic plus a matrix buffers a new additive term',
    )
    test_close(
        'polyadic scalar left mtimes',
        poly_full(2 * P),
        2 * P_ref,
        1e-14,
        1e-14,
        'left scalar multiplication scales the buffered polyadic cores',
    )
    test_close(
        'polyadic scalar right mtimes',
        poly_full(P * 3),
        3 * P_ref,
        1e-14,
        1e-14,
        'right scalar multiplication scales the buffered polyadic cores',
    )
    v = np.arange(1.0, 5.0).reshape(-1, 1)
    test_close(
        'polyadic vector mtimes',
        P @ v,
        P_ref @ v,
        1e-14,
        1e-14,
        'polyadic multiplication by a dense vector matches the opened matrix',
    )
    test_close(
        'polyadic transpose',
        poly_full(P.T),
        P_ref.T,
        1e-14,
        1e-14,
        'polyadic transpose transposes every core and swaps prefixes with suffixes',
    )
    test_close(
        'polyadic ctranspose',
        poly_full(poly_ctranspose(P)),
        P_ref.conj().T,
        1e-14,
        1e-14,
        'polyadic conjugate transpose conjugates and transposes every core',
    )
    test_close(
        'polyadic kron matrix',
        poly_full(poly_kron(Polyadic([[P1]]), P2)),
        np.kron(P1, P2),
        1e-14,
        1e-14,
        'polyadic kron appends matrix cores without opening the product',
    )
