"""
Tests sparse, tensor-product, and simple graph utilities. Syntax:

    test_sparse_tensor_graph_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks small sparse-format transforms, Kronecker-matrix action,
graph pruning, permutation group metadata, tuple enumeration, connectivity,
and simple bin packing against explicit references.

Translated from test_sparse_tensor_graph_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import binpack, conmat, kronm, kronm_new, perm_group, prune_subgraphs, sparse2csr, swizzle
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_sparse_tensor_graph_suite():
    """small sparse, tensor-product, graph, and combinatorial helpers must preserve deterministic
    reference behaviour.
    """

    # Check sparse logical matrix conversion to partial CSR indexing
    A = sps.csc_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 0, 0]], dtype=bool))
    row_ptr, col_idx = sparse2csr(A)
    # DIV: 8fef6b1a89073cd2090e78
    test_close(
        'sparse2csr row pointer',
        row_ptr,
        np.array([1, 2, 4, 4]),
        1e-15,
        1e-15,
        'CSR row pointers are one-based and mark row starts plus the final sentinel',
    )
    test_close(
        'sparse2csr column index',
        col_idx,
        np.array([2, 1, 3]),
        1e-15,
        1e-15,
        'CSR column indices list each row non-zero in row-major order',
    )

    # Check Kronecker-matrix multiplication without opening the product
    # DIV: 08744bf620a1858fd65f7d
    Q = [
        np.array([[1.0, 2.0], [0.0, -1.0]]),
        np.array([[2.0, 0.0], [1.0, 3.0]]),
        np.array([[0.0, 1.0], [4.0, -2.0]]),
    ]
    X = np.arange(1.0, 17.0).reshape(8, 2, order='F')
    K = np.kron(np.kron(Q[0], Q[1]), Q[2])
    test_close(
        'kronm matrix action',
        kronm(Q, X),
        K @ X,
        1e-14,
        1e-14,
        'kronm must match explicit Kronecker product multiplication',
    )
    test_close(
        'kronm_new matrix action',
        kronm_new(Q, X),
        K @ X,
        1e-14,
        1e-14,
        'kronm_new must match explicit Kronecker product multiplication',
    )

    # Check subgraph pruning removes strict subsets while preserving maximal rows
    subgraphs = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=bool)
    subgraphs_ref = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    # DIV: 8ad5c5e26c55c89a8b5ebc
    test_true(
        'prune_subgraphs',
        np.array_equal(prune_subgraphs(subgraphs), subgraphs_ref),
        'subgraphs contained entirely inside larger subgraphs are removed',
    )

    # Check a small permutation group table
    G = perm_group('S3')
    test_close(
        'perm_group S3 class sizes',
        G['class_sizes'],
        np.array([1, 2, 3]),
        1e-15,
        1e-15,
        'S3 has identity, two 3-cycles, and three transpositions',
    )
    test_close(
        'perm_group S3 characters',
        G['class_characters'],
        np.array([[1, 1, 1], [1, 1, -1], [2, -1, 0]]),
        1e-15,
        1e-15,
        'S3 irreducible character table has the standard three rows',
    )
    test_true(
        'perm_group S3 order',
        G['order'] == np.sum(G['class_sizes']),
        'the group order equals the sum of its conjugacy class sizes',
    )

    # Check tuple enumeration independent of random output order
    # DIV: 5de13a7eee4217e1904a05
    rng_state = np.random.get_state()
    try:
        np.random.seed(1)
        tuples = swizzle([np.array([1, 2]), np.array([3, 4, 5])])
    finally:
        np.random.set_state(rng_state)
    tuples_ref = np.array([[1, 3], [1, 4], [1, 5], [2, 3], [2, 4], [2, 5]])
    test_close(
        'swizzle tuple set',
        local_sortrows(tuples),
        tuples_ref,
        1e-15,
        1e-15,
        'swizzle enumerates the Cartesian product of the supplied index rows',
    )

    # Check molecular connectivity on a four-point geometry
    xyz = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
    conn_ref = np.array([[0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]], dtype=float)
    # DIV: 50253665287a5f5a80e3f7
    test_close(
        'conmat four-point graph',
        conmat(xyz, 0.75).astype(float),
        conn_ref,
        1e-15,
        1e-15,
        'conmat connects points whose Euclidean separation is below the cutoff',
    )

    # Check simple first-fit bin packing indices
    bins = binpack(np.array([4, 2, 1, 5, 3]), 5)
    # DIV: 47e89812b3656da8e35fe3
    pack_ok = (
        len(bins) == 4
        and np.array_equal(bins[0], np.array([0]))
        and np.array_equal(bins[1], np.array([1, 2]))
        and np.array_equal(bins[2], np.array([3]))
        and np.array_equal(bins[3], np.array([4]))
    )
    test_true(
        'binpack deterministic indices',
        pack_ok,
        'binpack fills bins greedily from the remaining list and returns original indices',
    )


def local_sortrows(table: np.ndarray) -> np.ndarray:
    """Sort the rows of a real table that carries no missing values.

    DIV: 00a5ca5f2cb44cc53da7b4

    Parameters
    ----------
    table : np.ndarray
        Two-dimensional array whose rows are to be ordered.

    Returns
    -------
    np.ndarray
        The same rows, ascending lexicographic with the first column as the
        primary key.
    """

    # sorted() is stable and tuple comparison is lexicographic; the only rows
    # sorted here are the small positive integers swizzle() enumerates
    order = sorted(range(table.shape[0]), key=lambda row_index: tuple(table[row_index, :]))

    return table[order, :]
