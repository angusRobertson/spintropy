"""The cheapest available matrix norm.

Target: src/spintropy/kernel/utilities/cheap_norm.py

On the CPU the function returns the 1-norm, the largest absolute column sum.
For canonical CSC or CSR storage in double precision the number is summed
directly from the storage in ascending row order, the order scipy sums it in
through 1.17, and these tests count the calls to scipy's norm, which only other
storage may still make. Scipy 1.18 sums in another order, so these tests hold the
direct sum to a hand sum to the last bit where one is given, and to scipy's number
to rounding. A dense matrix goes to numpy's norm. Every number is
also held to an independent identity: the largest column sum of the absolute
values of a dense copy. The polyadic estimator is covered by the upstream
oracle suite of the matrix utilities.

The last tests hold the direct sum to numbers summed by hand, in which the
order of the additions decides the last bits: 2^53 followed by eight ones sums
to 2^53 from the first row down, and to 2^53 + 8 in numpy's pairwise order.
They also count the sparse matrices that one call constructs, through a profile
hook on scipy's base class constructor, which no route through scipy's sparse
arithmetic can avoid: summing the storage directly constructs none.
"""

from __future__ import annotations

import sys
from pathlib import PurePath

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg

from spintropy import cheap_norm

_RNG_SEED = 20261029


def _dense_matrix(rows: int, cols: int, complex_valued: bool) -> np.ndarray:
    """A dense matrix with about half of its entries exact zeros and its last column all zero."""

    # Random values, then exact zeros at random and down the last column
    rng = np.random.default_rng(_RNG_SEED + 31 * rows + cols)
    matrix = rng.standard_normal((rows, cols))
    if complex_valued:
        matrix = matrix + 1j * rng.standard_normal((rows, cols))
    matrix[rng.random((rows, cols)) < 0.5] = 0
    matrix[:, -1] = 0
    return matrix


def _counting_scipy_norm(monkeypatch) -> list:
    """Replace scipy.sparse.linalg.norm by a spy that records each call and then takes the norm as usual."""

    # Every call appends to the list the caller reads
    calls = []
    real_norm = scipy.sparse.linalg.norm

    def counting_norm(*args, **kwargs):
        # Record the call, then take the norm with scipy
        calls.append(1)
        return real_norm(*args, **kwargs)

    monkeypatch.setattr(scipy.sparse.linalg, 'norm', counting_norm)
    return calls


def _column_sum_identity(matrix) -> float:
    """The 1-norm from a dense copy: the largest column sum of the absolute values."""

    # Densify, take absolute values, sum each column, keep the largest
    dense = matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)
    return float(np.max(np.sum(np.abs(dense), axis=0)))


_SHAPES = pytest.mark.parametrize('rows, cols', [(1, 1), (6, 6), (9, 4), (3, 8)], ids=['1x1', 'square', 'tall', 'wide'])


@_SHAPES
@pytest.mark.parametrize('complex_valued', [False, True], ids=['real', 'complex'])
@pytest.mark.parametrize(
    'container', [sps.csr_matrix, sps.csc_matrix, sps.csr_array, sps.csc_array], ids=lambda c: c.__name__
)
def test_canonical_sparse_storage_is_summed_without_calling_scipy(monkeypatch, container, complex_valued, rows, cols):
    """Canonical CSC and CSR storage is summed directly, to rounding what scipy's norm gives."""

    # A canonical sparse matrix with one stored zero among its entries
    matrix = container(_dense_matrix(rows, cols, complex_valued))
    if matrix.nnz > 0:
        matrix.data[0] = 0
    expected = float(scipy.sparse.linalg.norm(matrix.copy(), 1))

    # The norm, with every call to scipy's sparse norm counted
    calls = _counting_scipy_norm(monkeypatch)
    norm = cheap_norm(matrix)
    assert calls == []

    # Scipy's number and the column-sum identity, both to rounding
    assert isinstance(norm, float)
    assert norm == pytest.approx(expected, rel=1e-14, abs=0)
    assert norm == pytest.approx(_column_sum_identity(matrix), rel=1e-14, abs=0)


def test_an_empty_sparse_matrix_has_a_zero_norm(monkeypatch):
    """A sparse matrix with no stored entries is summed directly to zero."""

    # No stored entries at all
    calls = _counting_scipy_norm(monkeypatch)
    assert cheap_norm(sps.csc_matrix((5, 3), dtype=complex)) == 0.0
    assert calls == []


def _duplicate_csr() -> sps.csr_matrix:
    """A CSR matrix whose two stored entries share a position and cancel."""

    # Two entries at (0, 1) that sum to zero, which scipy sums before taking absolute values
    return sps.csr_matrix((np.array([1.5 - 2.0j, -1.5 + 2.0j]), np.array([1, 1]), np.array([0, 2, 2])), shape=(2, 3))


def _unsorted_csc() -> sps.csc_matrix:
    """A CSC matrix whose single column holds its rows in descending order.

    Summed in ascending row order, as scipy sums it through 1.17, each unit is
    lost against 1e16 and the sum is 1e16; summed in storage order the two units
    add first and the sum is 1e16 + 2.
    """

    # Rows 2, 1, 0 in that order in column 0
    return sps.csc_matrix((np.array([1.0, 1.0, 1.0e16]), np.array([2, 1, 0]), np.array([0, 3])), shape=(3, 1))


@pytest.mark.parametrize(
    'make_matrix',
    [
        lambda: sps.coo_matrix(_dense_matrix(6, 6, True)),
        lambda: sps.csr_matrix(_dense_matrix(6, 6, True).astype(np.complex64)),
        lambda: sps.csr_matrix(_dense_matrix(6, 6, False).astype(np.float32)),
        _duplicate_csr,
        _unsorted_csc,
    ],
    ids=['coo', 'complex64', 'float32', 'duplicate entries', 'unsorted rows'],
)
def test_other_sparse_storage_still_goes_through_scipy(monkeypatch, make_matrix):
    """Storage the direct sum does not cover is handed to scipy's norm, and its number is returned."""

    # The number scipy gives on a copy of the matrix
    matrix = make_matrix()
    expected = float(scipy.sparse.linalg.norm(matrix.copy(), 1))

    # One call to scipy, and its number
    calls = _counting_scipy_norm(monkeypatch)
    assert cheap_norm(matrix) == expected
    assert calls == [1]


def test_duplicate_entries_are_summed_before_their_absolute_values():
    """Two stored entries at one position cancel, so the norm is zero, as scipy has it."""

    # The duplicates cancel exactly
    assert cheap_norm(_duplicate_csr()) == 0.0


def test_unsorted_rows_give_the_sum_to_rounding():
    """A column stored out of row order goes to scipy, whose order decides only the last bits."""

    # The units are lost against 1e16 in some orders and not in others
    assert cheap_norm(_unsorted_csc()) == pytest.approx(1.0e16, rel=1e-15, abs=0)


@_SHAPES
@pytest.mark.parametrize('complex_valued', [False, True], ids=['real', 'complex'])
def test_a_dense_matrix_gives_numpy_s_one_norm(rows, cols, complex_valued):
    """A dense matrix gives numpy's 1-norm, and the column-sum identity to rounding."""

    # Dense input, numpy's number and the identity
    matrix = _dense_matrix(rows, cols, complex_valued)
    norm = cheap_norm(matrix)
    assert norm == float(np.linalg.norm(matrix, 1))
    assert norm == pytest.approx(_column_sum_identity(matrix), rel=1e-14, abs=0)


@pytest.mark.parametrize(
    'kwargs, message',
    [
        ({'t': 0}, '^t must be a positive real integer.$'),
        ({'t': True}, '^t must be a positive real integer.$'),
        ({'t': 1.5}, '^t must be a positive real integer.$'),
        ({'itmax': 1}, '^itmax must be a real integer greater than one.$'),
        ({'itmax': False}, '^itmax must be a real integer greater than one.$'),
    ],
    ids=['t zero', 't bool', 't fraction', 'itmax one', 'itmax bool'],
)
def test_the_grumble_refuses_bad_estimator_settings(kwargs, message):
    """The estimator's settings are checked, with the messages of the MATLAB original."""

    # Any matrix will do, the refusal comes first
    with pytest.raises(ValueError, match=message):
        cheap_norm(np.eye(3), **kwargs)


def test_the_grumble_refuses_what_is_not_a_matrix():
    """Something that cannot multiply a vector is refused."""

    # A string has no matrix product
    with pytest.raises(ValueError, match='^A must be a matrix or a polyadic.$'):
        cheap_norm('not a matrix')


def _with_sparse_constructions_counted(function, *args) -> tuple:
    """Call a function under a profile hook that counts the scipy sparse matrices and arrays it constructs."""

    # Every scipy sparse matrix or array runs the base class constructor of scipy/sparse/_base.py once
    constructions: list[int] = []

    def count_constructions(frame, event, arg):
        # Only Python-level calls of that one constructor are counted
        if event == 'call' and frame.f_code.co_name == '__init__':
            if PurePath(frame.f_code.co_filename).parts[-3:] == ('scipy', 'sparse', '_base.py'):
                constructions.append(1)

    # Profile the one call, then put back whatever hook was there before
    previous_hook = sys.getprofile()
    sys.setprofile(count_constructions)
    try:
        result = function(*args)
    finally:
        sys.setprofile(previous_hook)
    return result, len(constructions)


# Matrices whose 1-norm is summed by hand. The 3-by-3 has the column sums
# |3 + 4i| + |5| = 10, |-2| = 2 and |1| + |-1| = 2. In the single columns, 2^53
# + 1 is a tie that rounds to the even 2^53, so eight ones added after 2^53 are
# lost one at a time and the sum is 2^53, while eight ones added before it make
# 8, and 2^53 + 8 is exact. Numpy's pairwise sum gives 2^53 + 8 for both.
_HAND_SUMMED = {
    'three by three': (np.array([[3 + 4j, 0, 1], [0, -2, 0], [5, 0, -1]]), 10.0),
    'large entry first': (np.array([[2.0**53]] + [[1.0]] * 8), 2.0**53),
    'large entry last': (np.array([[1.0]] * 8 + [[2.0**53]]), 2.0**53 + 8),
}


@pytest.mark.parametrize('case', list(_HAND_SUMMED))
@pytest.mark.parametrize(
    'container', [sps.csc_matrix, sps.csr_matrix, sps.csc_array, sps.csr_array], ids=lambda c: c.__name__
)
def test_canonical_storage_gives_the_hand_summed_norm_and_constructs_no_sparse_matrix(container, case):
    """The 1-norm of canonical storage is the hand sum, from the first row down, with no sparse matrix built."""

    # The matrix in canonical storage, and scipy's number on a copy of it
    dense, hand_sum = _HAND_SUMMED[case]
    matrix = container(dense)
    assert matrix.has_canonical_format
    scipy_number = float(scipy.sparse.linalg.norm(matrix.copy(), 1))

    # The norm, with the sparse matrices it constructs counted
    norm, constructions = _with_sparse_constructions_counted(cheap_norm, matrix)

    # The hand sum to the last bit, scipy's number to rounding, and nothing constructed
    assert norm == hand_sum
    assert norm == pytest.approx(scipy_number, rel=1e-14, abs=0)
    assert constructions == 0


@pytest.mark.parametrize(
    'container', [sps.csc_matrix, sps.csr_matrix, sps.csc_array, sps.csr_array], ids=lambda c: c.__name__
)
def test_long_columns_are_summed_from_the_first_row_down_with_no_sparse_matrix_constructed(container):
    """Columns long enough for a pairwise sum to differ are still summed one entry at a time."""

    # Two hundred rows of nonzero complex values spread over six decades
    rng = np.random.default_rng(_RNG_SEED)
    magnitudes = 10.0 ** rng.uniform(-3, 3, (200, 5))
    phases = np.exp(2j * np.pi * rng.random((200, 5)))
    matrix = container(magnitudes * phases)
    scipy_number = float(scipy.sparse.linalg.norm(matrix.copy(), 1))

    # The norm, with the sparse matrices it constructs counted
    norm, constructions = _with_sparse_constructions_counted(cheap_norm, matrix)

    # One entry at a time, by hand, because the builtin sum compensates from Python 3.12
    column_sums = []
    for column in np.abs(magnitudes * phases).T:
        total = 0.0
        for value in column:
            total += float(value)
        column_sums.append(total)

    # The hand sum to the last bit, scipy's number and the column-sum identity to rounding, and nothing constructed
    assert norm == max(column_sums)
    assert norm == pytest.approx(scipy_number, rel=1e-14, abs=0)
    assert norm == pytest.approx(_column_sum_identity(matrix), rel=1e-13, abs=0)
    assert constructions == 0
