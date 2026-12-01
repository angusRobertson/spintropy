"""Tests for kernel/utilities/iseye.py.

iseye.m asks isdiag(M) and then compares M*a with a for a random vector a.
MATLAB's sparse matrices never store a zero, and a scipy matrix can, so the
structural test has to read the values as well as the positions.

The expected verdicts on the sparse inputs are what iseye.m answered in MATLAB
R2025b, for the same elements given to sparse(i,j,v,3,3).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.utilities.iseye import _isdiag, iseye

SPARSE_FORMATS = ['csr', 'csc', 'coo']


def _sparse(rows: list, cols: list, values: list, sparse_format: str):
    """A 3 x 3 sparse matrix holding exactly the elements it is given, zeros included."""
    return getattr(sps, f'{sparse_format}_matrix')(
        (np.asarray(values, dtype=float), (np.asarray(rows), np.asarray(cols))), shape=(3, 3)
    )


@pytest.mark.parametrize('sparse_format', SPARSE_FORMATS)
def test_a_stored_zero_off_the_diagonal_is_not_structure(sparse_format):
    """sparse([1 1 2 3],[1 2 2 3],[1 0 1 1],3,3) is the unit matrix to iseye.m."""
    matrix = _sparse([0, 0, 1, 2], [0, 1, 1, 2], [1.0, 0.0, 1.0, 1.0], sparse_format)
    assert matrix.nnz == 4
    assert iseye(matrix) is True


@pytest.mark.parametrize('sparse_format', SPARSE_FORMATS)
def test_the_callers_matrix_keeps_what_it_stores(sparse_format):
    """The stored zero is only looked past, never removed from the caller's arrays."""
    matrix = _sparse([0, 0, 1, 2], [0, 1, 1, 2], [1.0, 0.0, 1.0, 1.0], sparse_format)
    stored_values = matrix.data.copy()
    iseye(matrix)
    np.testing.assert_array_equal(matrix.data, stored_values)


@pytest.mark.parametrize('sparse_format', SPARSE_FORMATS)
def test_a_stored_zero_on_the_diagonal_is_still_a_zero(sparse_format):
    """sparse([1 2 3],[1 2 3],[1 0 1],3,3) is diagonal and is not the unit matrix."""
    matrix = _sparse([0, 1, 2], [0, 1, 2], [1.0, 0.0, 1.0], sparse_format)
    assert iseye(matrix) is False


@pytest.mark.parametrize('sparse_format', SPARSE_FORMATS)
def test_a_tiny_off_diagonal_element_is_structure(sparse_format):
    """1e-300 is not zero, to iseye.m's isdiag or here."""
    matrix = _sparse([0, 0, 1, 2], [0, 1, 1, 2], [1.0, 1e-300, 1.0, 1.0], sparse_format)
    assert iseye(matrix) is False


@pytest.mark.parametrize(
    'matrix, verdict',
    [
        (sps.eye(4, format='csr'), True),
        (sps.eye(4, format='dia'), True),
        (2 * sps.eye(4, format='csr'), False),
        (sps.csr_matrix((3, 3)), False),
        (sps.csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]])), False),
        (sps.csr_matrix(np.ones((2, 3))), False),
        (np.eye(4), True),
        (np.eye(4, dtype=complex), True),
        (2 * np.eye(4), False),
        (np.array([[1.0, 1.0], [0.0, 1.0]]), False),
        (np.zeros((2, 3)), False),
    ],
    ids=[
        'sparse-unit',
        'dia-unit',
        'sparse-twice-unit',
        'sparse-zero',
        'sparse-off-diagonal',
        'sparse-rectangular',
        'dense-unit',
        'dense-complex-unit',
        'dense-twice-unit',
        'dense-off-diagonal',
        'dense-rectangular',
    ],
)
def test_what_stores_no_zero_reads_as_it_always_did(matrix, verdict):
    """Matrices that store neither a zero nor a repeat take the verdict iseye.m gives them."""
    assert iseye(matrix) is verdict


@pytest.mark.parametrize('not_numeric', [np.array(['a']), [1.0], 'a', None], ids=['strings', 'list', 'char', 'none'])
def test_what_is_not_numeric_is_refused(not_numeric):
    """The grumble of iseye.m refuses what isnumeric refuses, with its message."""
    with pytest.raises(ValueError, match=r'^M must be numeric\.$'):
        iseye(not_numeric)


# Elements of 3 x 3 matrices that store zeros: rows, columns, values, whether diagonal, whether the unit matrix
ALL_ROWS = [0, 0, 0, 1, 1, 1, 2, 2, 2]
ALL_COLS = [0, 1, 2, 0, 1, 2, 0, 1, 2]
STORED_ZERO_CASES = [
    (ALL_ROWS, ALL_COLS, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], True, True),
    (ALL_ROWS, ALL_COLS, [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0], True, False),
    ([0, 1, 2], [1, 2, 0], [0.0, 0.0, 0.0], True, False),
    ([0, 0, 1, 1, 2], [0, 1, 1, 2, 2], [1.0, 0.0, 1.0, -1.0, 1.0], False, False),
    ([0, 0, 1, 1, 2], [0, 1, 1, 2, 2], [1.0, 0.0, 1.0, 1e-300, 1.0], False, False),
    ([0, 0, 1, 1, 2], [0, 1, 1, 2, 2], [1.0, 0.0, 1.0, 1.0j, 1.0], False, False),
]
STORED_ZERO_IDS = ['unit', 'twice-unit', 'nothing-but-zeros', 'negative', 'tiny', 'imaginary']


@pytest.mark.parametrize('sparse_format', SPARSE_FORMATS)
@pytest.mark.parametrize('rows, cols, values, diagonal, unit', STORED_ZERO_CASES, ids=STORED_ZERO_IDS)
def test_a_matrix_storing_zeros_reads_as_its_dense_copy_reads(rows, cols, values, diagonal, unit, sparse_format):
    """A zero stored or not is the same matrix: the dense branch, which sees no storage, is the oracle."""
    matrix = getattr(sps, f'{sparse_format}_matrix')((np.asarray(values), (rows, cols)), shape=(3, 3))
    assert matrix.nnz == len(values)
    dense = matrix.toarray()

    # The structural test, sparse against dense, against what the elements say by eye
    assert bool(_isdiag(matrix)) is bool(_isdiag(dense)) is diagonal

    # The whole verdict, sparse against dense, against what the elements say by eye
    assert iseye(matrix) is iseye(dense) is unit
