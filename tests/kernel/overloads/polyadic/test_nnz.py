"""Tests for kernel/overloads/polyadic/nnz.py.

The reference answers are @polyadic/nnz.m's own, printed by MATLAB R2025b. The
.m calls nnz on each element, and on an opium that is the class's own method:
zero for a zero coefficient, one otherwise.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.nnz import nnz
from spintropy.kernel.overloads.polyadic.plus import plus


def test_a_zero_opium_core_counts_nothing():
    """nnz(polyadic({{opium(2,0),eye(3)}})) is 3."""
    assert nnz(Polyadic([[Opium(2, 0), np.eye(3)]])) == 3


def test_a_unit_opium_core_counts_one():
    """nnz(polyadic({{opium(2,1),eye(3)}})) is 4."""
    assert nnz(Polyadic([[Opium(2, 1), np.eye(3)]])) == 4


def test_a_scaled_opium_core_counts_one():
    """Any non-zero coefficient, as nnz(opium(4,2)) is 1."""
    assert nnz(Polyadic([[Opium(2, 3.5), np.eye(3)]])) == 4


def test_zero_opiums_count_nothing_in_the_prefix_and_the_suffix():
    """The prefix and suffix loops read each element the same way."""
    polyadic = Polyadic([[np.eye(3)]])
    polyadic.prefix = [Opium(3, 0)]
    polyadic.suffix = [Opium(3, 0), Opium(3, 1)]
    assert nnz(polyadic) == 3 + 0 + 0 + 1


def test_a_nested_polyadic_counts_its_zero_opium_too():
    """A polyadic core recurses into the same count."""
    assert nnz(Polyadic([[Polyadic([[Opium(2, 0), np.eye(2)]]), sps.eye(3, format='csc')]])) == 2 + 3


def test_a_polyadic_of_a_zero_opium_is_a_zero_summand():
    """plus(polyadic({{opium(4,0)}}),polyadic({{B}})) is the double B in the .m, in both orders, by its nnz shortcut.

    MATLAB's simplify collapses the surviving one-core polyadic to its matrix, which
    the zero term of the longer path would stop it doing.
    """
    summand = np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 5.0]])
    for answer in (
        plus(Polyadic([[Opium(4, 0)]]), Polyadic([[summand]])),
        plus(Polyadic([[summand]]), Polyadic([[Opium(4, 0)]])),
    ):
        assert isinstance(answer, np.ndarray)
        np.testing.assert_array_equal(answer, summand)


def test_an_opium_scaled_to_zero_counts_nothing():
    """nnz(polyadic({{opium(2,1)*0,eye(3)}})) is 3: arithmetic is how a zero opium arises."""
    assert nnz(Polyadic([[Opium(2) * 0, np.eye(3)]])) == 3
    assert nnz(Polyadic([[0 * Opium(2), np.eye(3)]])) == 3


def test_matrix_and_scalar_elements_count_their_non_zeros():
    """The arms that always worked: dense, sparse and a scalar."""
    polyadic = Polyadic([[np.array([[1.0, 0.0], [0.0, 2.0]]), sps.csc_matrix(np.array([[0.0, 3.0], [0.0, 0.0]]))]])
    assert nnz(polyadic) == 3
