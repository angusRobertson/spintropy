"""Tests for kernel/utilities/istraceless.py.

Target: src/spintropy/kernel/utilities/istraceless.py

`istraceless.m` treats the zero matrix as traceless: its decision line
compares with `<=`, not `<`:

    A=(abs(trace(M))<=precision*norm_m);

The two comparisons differ for exactly one class of input, and the `.m` says
why in three lines: it sets `precision=eps(class(M))` and
`norm_m=cheap_norm(M)`, and `cheap_norm.m` returns `norm(A,1)` for a non-polyadic
argument. `norm(A,1)` is zero only for the all-zero matrix, so the threshold
`precision*norm_m` is zero only there, and `abs(0) < 0` is false while
`abs(0) <= 0` is true. Every other matrix has a strictly positive threshold and
is decided the same way by both comparisons.

Both halves are asserted here: the zero matrix reports traceless, and the
matrices with a positive norm report what `<` would report, so an edit that
changed the verdict beyond that one input class would show up.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import cheap_norm
from spintropy.kernel.utilities.istraceless import istraceless


@pytest.mark.parametrize('n', [1, 2, 3, 5])
def test_zero_matrix_is_traceless(n):
    """The one input `<=` and `<` decide differently: `cheap_norm` is zero, so the threshold is."""

    M = np.zeros((n, n))
    assert cheap_norm(M) == 0.0
    assert istraceless(M)


def test_zero_matrix_is_traceless_when_sparse():
    """Sparse takes the other branch of the precision and trace lookups."""

    M = sps.csr_matrix((4, 4))
    assert cheap_norm(M) == 0.0
    assert istraceless(M)


def test_zero_matrix_is_traceless_when_complex():
    """`eps(class(M))` is the same for complex, and the trace is still exactly zero."""

    M = np.zeros((3, 3), dtype=complex)
    assert istraceless(M)


def test_traceless_matrix_with_a_positive_norm_is_unaffected():
    """`diag(1,-1)` has trace 0 and norm 1: true under both `<` and `<=`."""

    M = np.diag([1.0, -1.0])
    assert cheap_norm(M) > 0.0
    assert istraceless(M)


def test_non_traceless_matrix_is_still_rejected():
    """The repair must not widen: `eye(2)` has trace 2 against a threshold of eps."""

    M = np.eye(2)
    assert cheap_norm(M) > 0.0
    assert not istraceless(M)


def test_grumble_rejects_a_non_matrix():
    """A string is refused, as the `.m`'s `~isnumeric(M)` refuses it.

    A string is refused on both sides, so this test pins that agreement and
    claims nothing wider.
    """

    with pytest.raises(ValueError, match='M must be numeric.'):
        istraceless('not a matrix')


@pytest.mark.parametrize(
    'literal, expected',
    [
        ([[1, 0], [0, -1]], True),
        ([[1.0, 0.0], [0.0, -1.0]], True),
        (((1, 2), (3, 1)), False),
        (1.0, False),
        (5, False),
        (0.0, True),
    ],
)
def test_array_likes_are_taken_as_matlab_literals(literal, expected):
    """A list, tuple or Python number is a MATLAB double literal; a bare number is 1x1."""

    assert bool(istraceless(literal)) is expected


def test_an_array_like_agrees_with_the_same_ndarray():
    """Converting at entry gives what the equal float ndarray gave."""

    literal = [[2.0, 1.0], [1.0, -2.0]]
    assert istraceless(literal) == istraceless(np.array(literal))


@pytest.mark.parametrize('bad', [True, np.array([[True]]), [[True, False], [False, True]], [[1, 'a'], [2, 3]], None])
def test_logical_and_non_numeric_values_are_refused(bad):
    """`isnumeric(true)` is false, and so is every non-numeric value."""

    with pytest.raises(ValueError, match='M must be numeric.'):
        istraceless(bad)
