"""Tests for tests/lib/test_true.py: what a condition has to be to pass.

test_true.m evaluates `isscalar(condition)&&(condition~=0)`. In MATLAB R2025b, a speye(2) and a sparse(0) each
record one failure and return false, and a sparse(1) passes. numpy cannot read a sparse matrix as an array, so
np.asarray wraps it in a zero-dimensional object array, and the truth of that is scipy's: it raises for any shape
but 1x1, and at 1x1 it counts stored entries, so a stored zero passes.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.tests.conftest import clear_failures, recorded_failures
from spintropy.tests.lib.test_true import test_true as check_true

STORED_ZERO = sps.csr_matrix((np.array([0.0]), (np.array([0]), np.array([0]))), shape=(1, 1))


@pytest.fixture(autouse=True)
def empty_failure_bag() -> Iterator[None]:
    """Each check starts from an empty bag, and a deliberate failure leaves nothing behind."""

    clear_failures()
    yield
    clear_failures()


@pytest.mark.parametrize(
    'condition',
    [
        sps.eye(2, format='csr'),
        sps.csr_matrix((1, 2)),
        sps.csr_matrix((0, 0)),
        sps.csr_matrix((1, 1)),
        STORED_ZERO,
    ],
    ids=['two by two', 'one by two', 'empty', 'one by one zero', 'stored zero'],
)
def test_a_sparse_condition_that_does_not_hold_records_a_failure(condition):
    """A failure is recorded and returned, never raised, so later checks in the test still run."""

    assert check_true('lbl', condition, 'why') is False
    assert list(recorded_failures()) == ['FAIL: lbl -- why']


def test_a_sparse_one_by_one_nonzero_passes():
    """sparse(1) is scalar and nonzero."""

    assert check_true('lbl', sps.csr_matrix(np.array([[1.0]])), 'why') is True
    assert list(recorded_failures()) == []


@pytest.mark.parametrize(
    ('condition', 'passed'),
    [
        (True, True),
        (False, False),
        (1, True),
        (0.0, False),
        (np.array([True]), True),
        (np.array([True, True]), False),
        (np.array([]), False),
    ],
    ids=['true', 'false', 'one', 'zero', 'one element', 'two elements', 'empty'],
)
def test_a_dense_condition_reads_as_before(condition, passed):
    """numel 1 and nonzero, for everything numpy can read."""

    assert check_true('lbl', condition, 'why') is passed


@pytest.mark.parametrize(
    'matrix',
    [
        np.eye(2),
        np.zeros((1, 2)),
        np.ones((2, 1)),
        np.zeros((1, 1)),
        np.ones((1, 1)),
        np.array([[2.5]]),
        np.array([[-1.0]]),
        np.array([[1j]]),
    ],
    ids=['two by two', 'empty row', 'full column', 'zero', 'one', 'scalar', 'negative', 'imaginary'],
)
def test_a_sparse_condition_reads_as_the_same_matrix_stored_full(matrix):
    """isscalar and ~=0 ask about the matrix and not its storage, so the dense route, unchanged, is the reference."""

    assert check_true('lbl', sps.csr_matrix(matrix), 'why') is check_true('lbl', matrix, 'why')


def test_a_stored_zero_reads_as_a_zero():
    """A stored entry is not a value: sparse(0) with its zero kept explicit is still false, as the full zero is."""

    assert check_true('lbl', STORED_ZERO, 'why') is check_true('lbl', STORED_ZERO.toarray(), 'why')


def test_text_is_refused():
    """The grumble's logical-or-numeric test."""

    with pytest.raises(ValueError, match='condition must be logical or numeric'):
        check_true('lbl', 'yes', 'why')
