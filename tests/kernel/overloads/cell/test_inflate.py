"""Tests for kernel/overloads/cell/inflate.py.

The reference is the .m's dispatch, as MATLAB R2025b ran it: inflate(A{n}) on a
cell element reaches @cell/inflate again, so a nested cell array is inflated all
the way down, and @double/inflate leaves a matrix alone.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.kernel.overloads.cell.inflate import inflate

# inflate(polyadic({{[1 2;3 4],eye(2)}})), printed by MATLAB R2025b
# fmt: off
ML_KRON = np.array([[1.0, 0.0, 2.0, 0.0],
                    [0.0, 1.0, 0.0, 2.0],
                    [3.0, 0.0, 4.0, 0.0],
                    [0.0, 3.0, 0.0, 4.0]])
# fmt: on


def _polyadic():
    """The polyadic whose inflated form MATLAB printed."""
    return Polyadic([[np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2)]])


def _assert_inflated(element):
    """A plain sparse matrix holding the printed kron, no polyadic left."""
    assert not isinstance(element, Polyadic)
    assert sps.issparse(element)
    np.testing.assert_array_equal(element.toarray(), ML_KRON)


def test_a_flat_list_is_inflated():
    """The case that always worked."""
    _assert_inflated(inflate([_polyadic()])[0])


def test_a_nested_list_is_inflated_all_the_way_down():
    """inflate({{P1,P2}}) is {{inflate(P1),inflate(P2)}}, the outer and inner cells kept."""
    answer = inflate([[_polyadic(), _polyadic()]])
    assert isinstance(answer, list) and len(answer) == 1
    assert isinstance(answer[0], list) and len(answer[0]) == 2
    _assert_inflated(answer[0][0])
    _assert_inflated(answer[0][1])


def test_a_list_of_lists_inflates_every_element():
    """A 2-D cell array as a list of lists, {P1 P2;P3 P4}: numel reaches every element in the .m."""
    answer = inflate([[_polyadic(), _polyadic()], [_polyadic(), _polyadic()]])
    for row in answer:
        for element in row:
            _assert_inflated(element)


def test_a_deeper_nesting_is_inflated_too():
    """The recursion has no depth limit in the .m."""
    _assert_inflated(inflate([[[[_polyadic()]]]])[0][0][0][0])


def test_a_matrix_is_left_alone():
    """@double/inflate has no effect, at any depth."""
    matrix = 2 * np.eye(2)
    answer = inflate([matrix, [matrix]])
    assert answer[0] is matrix
    assert answer[1][0] is matrix


def test_the_input_list_is_not_written_through():
    """MATLAB's value semantics: the caller's cell array still holds its polyadics."""
    polyadic = _polyadic()
    cell_array = [[polyadic]]
    inflate(cell_array)
    assert cell_array[0][0] is polyadic


def test_three_levels_of_nesting_reach_the_polyadic():
    """inflate({{{P}}}) printed the kron at the third level, by MATLAB R2025b; the kron is also numpy's own."""
    leaf = inflate([[[_polyadic()]]])[0][0][0]
    assert not isinstance(leaf, Polyadic)
    leaf_dense = leaf.toarray() if sps.issparse(leaf) else np.asarray(leaf)
    np.testing.assert_array_equal(leaf_dense, ML_KRON)
    np.testing.assert_array_equal(leaf_dense, np.kron(np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2)))
