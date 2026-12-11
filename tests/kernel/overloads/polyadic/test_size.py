"""Tests for kernel/overloads/polyadic/size.py.

Target: src/spintropy/kernel/overloads/polyadic/size.py

`size.m` multiplies the row and column counts of the cores of the first term,
unless a prefix or a suffix sets the outer dimension. An implicit core is a
callable with no shape of its own: its dimensions are the ones the constructor
stored. MATLAB R2025b, with `core` the implicit core of a complex 2x3 matrix:

    size(polyadic({{core,[1 2;3 4]},{[1 1i;2 0],[1 0 2;0 3i 1]}}))   ->  [4 6]
    size(p'), size(p.')                                              ->  [6 4]
    size(kron(small,small))                                          ->  [4 9]
    size(prefix(2i,small)), size(suffix(small,2i))                   ->  [2 3]
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
from spintropy.kernel.overloads.polyadic.size import size

A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _core(matrix=A):
    """An implicit core that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_matrix_cores_multiply_their_dimensions():
    """The first term's rows and columns, each multiplied up."""
    polyadic = Polyadic([[np.ones((2, 3)), sps.eye(4, format='csr'), Opium(5, 1)]])

    assert size(polyadic) == [40, 60]


def test_an_implicit_core_reports_its_stored_dimensions():
    """`size(p)` of MATLAB's two-term example: [4 6], where the callable itself has no shape."""
    polyadic = Polyadic([[_core(), np.array([[1.0, 2.0], [3.0, 4.0]])], [np.array([[1, 1j], [2, 0]]), np.ones((2, 3))]])

    assert size(polyadic) == [4, 6]
    assert size(ctranspose(polyadic)) == [6, 4]


def test_the_stored_dimensions_are_what_is_read():
    """Without its stored dimensions an implicit core has none: the answer follows the metadata, not the callable."""
    polyadic = Polyadic([[_core(), Opium(2, 1)]])
    assert size(polyadic) == [4, 6]

    polyadic.core_dims[0][0] = [7, 5]

    assert size(polyadic) == [14, 10]


def test_two_implicit_cores():
    """`size(kron(small,small))` is [4 9] in MATLAB."""
    assert size(Polyadic([[_core(), _core()]])) == [4, 9]


def test_a_prefix_and_a_suffix_set_the_outer_dimensions():
    """The leftmost prefix gives the rows and the rightmost suffix the columns."""
    polyadic = Polyadic([[_core()]])
    polyadic.prefix = [np.ones((7, 5)), np.ones((5, 2))]
    polyadic.suffix = [np.ones((3, 8)), np.ones((8, 9))]

    assert size(polyadic) == [7, 9]


def test_one_dimension_at_a_time():
    """Dimension 0 is the rows and dimension 1 the columns."""
    polyadic = Polyadic([[_core(), Opium(2, 1)]])

    assert size(polyadic, 0) == 4
    assert size(polyadic, 1) == 6
    assert polyadic.shape == (4, 6)


def test_the_answers_are_python_integers():
    """A size is used as an array dimension."""
    answer = size(Polyadic([[_core(), np.eye(2)]]))

    assert all(type(value) is int for value in answer)


@pytest.mark.parametrize('dim', [2, -1, 0.5, [0, 1]])
def test_another_dimension_is_refused(dim):
    """The grumble of the `.m`, in the port's zero-based spelling."""
    with pytest.raises(ValueError, match='dim must be 0 or 1'):
        size(Polyadic([[np.eye(2)]]), dim)
