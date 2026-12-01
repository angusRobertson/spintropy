"""Tests for src/spintropy/kernel/eigenfields/rootmatch.py

The returned indices are 0-based and index into the caller's UNSORTED lists.
That is the one thing here that would not raise if it were wrong, so most of
what follows pins it down.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import rootmatch

EDGES = (1.0, 1.0, 1.0)


def test_equal_length_lists_match_by_field_order():
    """The fast path returns the sort permutations, not the identity."""
    idx1, idx2, idx3 = rootmatch([0.3, 0.1, 0.2], [0.2, 0.3, 0.1], [0.1, 0.2, 0.3], *EDGES)
    assert list(idx1) == [1, 2, 0]
    assert list(idx2) == [2, 0, 1]
    assert list(idx3) == [0, 1, 2]


def test_the_indices_are_zero_based_and_index_the_unsorted_input():
    """DIV: 5ff56fb9190190d5f59430 -- an off-by-one here would not raise."""
    field1 = np.array([0.9, 0.1])
    field2 = np.array([0.9, 0.1])
    field3 = np.array([0.9, 0.1])
    idx1, idx2, idx3 = rootmatch(field1, field2, field3, *EDGES)
    assert field1[idx1[0]] == pytest.approx(0.1)
    assert field1[idx1[1]] == pytest.approx(0.9)


def test_matched_roots_are_mutually_close():
    """With one extra root in the middle list, the match must skip the outlier."""
    field1 = np.array([0.10, 0.20])
    field2 = np.array([0.11, 0.85, 0.21])
    field3 = np.array([0.09, 0.19])
    idx1, idx2, idx3 = rootmatch(field1, field2, field3, *EDGES)
    assert len(idx1) == len(idx2) == len(idx3) == 2
    for a, b, c in zip(idx1, idx2, idx3):
        assert abs(field1[a] - field2[b]) < 0.05
        assert abs(field2[b] - field3[c]) < 0.05
    # the outlier at 0.85 is the one root left unmatched
    assert 1 not in list(idx2)


def test_matches_come_back_in_ascending_field_order():
    """The traceback accumulates backwards and is reversed before returning."""
    field1 = np.array([0.5, 0.1, 0.9])
    field2 = np.array([0.5, 0.1, 0.9, 0.7])
    field3 = np.array([0.5, 0.1, 0.9])
    idx1, _, _ = rootmatch(field1, field2, field3, *EDGES)
    assert np.all(np.diff(field1[idx1]) > 0)


# every way an input list can arrive empty, not just the three single ones
EMPTY_COMBINATIONS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


@pytest.mark.parametrize('empties', EMPTY_COMBINATIONS)
def test_the_empty_input_path_returns_three_values(empties):
    """KEEP: 6c1d0a96b899a7c354169c -- fixed arity on the one path that returns early.

    `len(result) == 3` is the assertion that matters, and it is deliberately not
    written as a property of each element. Asserting `all(r.size == 0 for r in
    result)` is VACUOUSLY TRUE of a bare empty array, so a version of this
    function that returned one empty array instead of three would satisfy it.

    Upstream `rootmatch.m` declares `[idx1,idx2,idx3]` with no `nargout`
    anywhere and sets all three to `[]` before its `Nothing to match` return, so
    three empty index vectors is the upstream answer rather than a choice made here.
    Measured against MATLAB R2025b: all of these variants return three empties.
    """
    fields = [np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([0.1, 0.2])]
    for which in empties:
        fields[which] = np.zeros(0)

    result = rootmatch(fields[0], fields[1], fields[2], *EDGES)

    assert isinstance(result, tuple)
    assert len(result) == 3
    idx1, idx2, idx3 = result
    for idx in (idx1, idx2, idx3):
        assert isinstance(idx, np.ndarray)
        assert idx.size == 0


def test_the_result_is_always_usable_as_a_fancy_index():
    """Empty results must still carry an integer dtype, or the caller raises.

    MATLAB returns 0x0 doubles and indexes with them happily; numpy refuses a
    float array as a subscript, so the integer dtype is load-bearing on this
    side and has no counterpart upstream. This is voitlander's `Match
    identity-poor leftovers by field continuation` branch, which reaches the
    empty path with no emptiness guard and fancy-indexes all three results
    immediately.
    """
    field = np.array([0.1, 0.2])
    idx1, idx2, idx3 = rootmatch(np.zeros(0), field, field, *EDGES)
    assert all(np.issubdtype(r.dtype, np.integer) for r in (idx1, idx2, idx3))
    assert field[idx1].size == 0
    assert field[idx2].size == 0
    assert field[idx3].size == 0


def test_edge_lengths_weight_the_continuation_cost():
    """A long edge tolerates a bigger field jump across it, and that picks the match.

    field1 offers two candidates equidistant in the unweighted cost. Stretching
    edge31 makes the 3->1 jump cheap and the first candidate wins; stretching
    edge12 instead makes the 1->2 jump cheap and the second one does.
    """
    field1 = np.array([0.0, 1.0])
    field2 = np.array([0.1])
    field3 = np.array([0.9])
    long_31 = rootmatch(field1, field2, field3, 1.0, 1.0, 10.0)
    long_12 = rootmatch(field1, field2, field3, 10.0, 1.0, 1.0)
    assert list(long_31[0]) == [0]
    assert list(long_12[0]) == [1]


def test_ties_are_broken_stably():
    """MATLAB's sort is stable; numpy's default argsort is not."""
    field = np.array([0.5, 0.5, 0.5, 0.1])
    idx1, _, _ = rootmatch(field, field, field, *EDGES)
    assert list(idx1) == [3, 0, 1, 2]


def test_all_matches_are_one_to_one():
    """No input root may be used twice, in any of the three lists."""
    field1 = np.array([0.1, 0.2, 0.3])
    field2 = np.array([0.1, 0.3])
    field3 = np.array([0.1, 0.2, 0.3, 0.4])
    idx1, idx2, idx3 = rootmatch(field1, field2, field3, *EDGES)
    for idx in (idx1, idx2, idx3):
        assert len(set(idx.tolist())) == len(idx)


@pytest.mark.parametrize('scalar', [0.7, np.float64(0.7), np.array(0.7), np.array([0.7]), np.array([[0.7]])])
def test_a_scalar_field_is_a_one_by_one_vector(scalar):
    """MATLAB has no 0-d array: isvector(0.7) is true because 0.7 is 1x1."""
    idx1, idx2, idx3 = rootmatch(scalar, scalar, scalar, *EDGES)
    assert list(idx1) == list(idx2) == list(idx3) == [0]


@pytest.mark.parametrize('edge', [np.array(1.0), np.array([1.0]), np.array([[1.0]]), np.float64(1.0), 1])
def test_an_edge_may_be_anything_matlab_calls_a_scalar(edge):
    """isscalar is numel(x)==1, so a 1x1 array is a legal edge distance.

    The lists are deliberately unequal in length so that the dynamic
    programme runs and the edge actually divides a continuation cost -- the
    equal-length fast path never touches it.
    """
    idx1, _, _ = rootmatch([0.1, 0.2], [0.1, 0.15, 0.2], [0.1, 0.2], edge, edge, edge)
    assert list(idx1) == [0, 1]


@pytest.mark.parametrize('position', [0, 1, 2])
def test_grumble_rejects_bad_fields(position):
    """A complex dtype, a matrix and a non-finite entry are all refused."""
    for bad in (np.array([1, 2], dtype=complex), np.ones((2, 2)), np.array([0.1, np.inf])):
        fields = [np.array([0.1]), np.array([0.1]), np.array([0.1])]
        fields[position] = bad
        with pytest.raises(ValueError, match=f'field{position + 1}'):
            rootmatch(fields[0], fields[1], fields[2], *EDGES)


@pytest.mark.parametrize('position', [0, 1, 2])
@pytest.mark.parametrize('bad_edge', [0.0, -1.0, np.inf, 'x', None, True])
def test_grumble_rejects_bad_edges(position, bad_edge):
    """Edge lengths are strictly positive finite real scalars."""
    edges = [1.0, 1.0, 1.0]
    edges[position] = bad_edge
    names = ('edge12', 'edge23', 'edge31')
    with pytest.raises(ValueError, match=names[position]):
        rootmatch([0.1], [0.1], [0.1], *edges)
