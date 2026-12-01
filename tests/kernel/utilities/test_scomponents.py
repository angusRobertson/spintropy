"""Contract of `scomponents`: Tarjan's strongly connected components, labelled from 1.

The `.m` takes its graph from `sparse2csr(sparse(A))`, whose `find` sees only the true entries, and a MATLAB
logical sparse matrix cannot store a false anyway. A scipy matrix can: `M.astype(bool)` keeps a stored zero as a
stored False. The labels asserted below for the logical matrices are the ones `scomponents.m` returned on R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components

from spintropy import scomponents


def _stored_false_pair() -> sps.csr_matrix:
    """Two nodes whose only stored entries are explicit False values at (0,1) and (1,0)."""

    return sps.csr_matrix((np.array([False, False]), (np.array([0, 1]), np.array([1, 0]))), shape=(2, 2))


def test_the_fixture_really_stores_its_false_entries():
    """Mutation guard: a fixture scipy had already tidied would prove nothing."""

    assert _stored_false_pair().nnz == 2
    assert sps.csc_matrix(([1.0, 0.0], ([0, 1], [1, 0])), shape=(2, 2)).astype(bool).nnz == 2


def test_a_stored_false_is_not_an_edge():
    """MATLAB on the same logical content, no true entries, returned [1;2]."""

    np.testing.assert_array_equal(scomponents(_stored_false_pair()), [1, 2])


def test_a_stored_false_from_astype_is_not_an_edge():
    """A stored 0.0 becomes a stored False under astype(bool): one true edge, labelled as if the False were absent."""

    matrix = sps.csc_matrix(([1.0, 0.0], ([0, 1], [1, 0])), shape=(2, 2)).astype(bool)
    without_the_false = sps.csr_matrix(np.array([[False, True], [False, False]]))

    np.testing.assert_array_equal(scomponents(matrix), scomponents(without_the_false))
    np.testing.assert_array_equal(scomponents(matrix), [2, 1])


def test_a_true_cycle_is_one_component():
    """MATLAB returned [1;1] for logical([0 1;1 0])."""

    matrix = sps.csr_matrix(np.array([[False, True], [True, False]]))

    np.testing.assert_array_equal(scomponents(matrix), [1, 1])


def test_a_stored_false_does_not_merge_a_true_chain_into_a_cycle():
    """0->1 is true and 1->0 is a stored False, so the two nodes stay separate components."""

    matrix = sps.csr_matrix((np.array([True, False]), (np.array([0, 1]), np.array([1, 0]))), shape=(2, 2))

    labels = scomponents(matrix)

    assert labels[0] != labels[1]


def test_the_input_is_not_changed():
    """The stored entries belong to the caller, so the elimination runs on a copy."""

    matrix = _stored_false_pair()

    scomponents(matrix)

    assert matrix.nnz == 2


def test_a_dense_argument_takes_the_same_route():
    """Dense and sparse spellings of one graph get one set of labels."""

    dense = np.array([[False, True, False], [True, False, False], [False, False, False]])

    np.testing.assert_array_equal(scomponents(dense), scomponents(sps.csr_matrix(dense)))


@pytest.mark.parametrize('seed', [1, 2, 3, 4, 5])
def test_the_partition_is_csgraphs_on_the_true_entries(seed):
    """Identity against an independent implementation: stored False entries added at random change no component."""

    rng = np.random.default_rng(seed)
    true_entries = rng.random((30, 30)) < 0.04
    stored_false = (rng.random((30, 30)) < 0.15) & ~true_entries
    rows, cols = np.nonzero(true_entries | stored_false)
    matrix = sps.csr_matrix((true_entries[rows, cols], (rows, cols)), shape=(30, 30))
    assert matrix.nnz > np.count_nonzero(true_entries)

    labels = scomponents(matrix)

    n_expected, expected = connected_components(sps.csr_matrix(true_entries), directed=True, connection='strong')
    assert np.unique(labels).size == n_expected
    pairs = {(int(mine), int(theirs)) for mine, theirs in zip(labels, expected)}
    assert len(pairs) == n_expected


def test_a_rectangular_matrix_is_refused():
    with pytest.raises(ValueError, match='the input must be a square logical matrix.'):
        scomponents(np.zeros((2, 3), dtype=bool))
