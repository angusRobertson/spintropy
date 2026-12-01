"""Tests for kernel/indexing/lm2lin.py: the index formula and the whole-number check of its input.

The index is the reference's ``L^2+L-M``, so the states of rank 0, 1 and 2 are numbered 0, then 1 to 3, then 4 to 8,
each rank in order of decreasing projection.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lm2lin

WHOLE_NUMBER_MESSAGE = 'all elements of the inputs must be real integers.'


def test_the_states_of_the_first_three_ranks_are_numbered_in_order():
    """Identity: ranks 0, 1 and 2 with decreasing projection fill 0 to 8 without a gap."""

    ranks = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
    projections = np.array([0, 1, 0, -1, 2, 1, 0, -1, -2])
    assert np.array_equal(lm2lin(ranks, projections), np.arange(9))


def test_a_float_that_holds_a_whole_number_gives_what_the_integer_gives():
    """The reference tests ``mod(x,1)``, not the class, so a whole float is accepted."""

    assert np.array_equal(
        lm2lin(np.array([2.0, 1.0]), np.array([1.0, 0.0])), lm2lin(np.array([2, 1]), np.array([1, 0]))
    )


@pytest.mark.parametrize(
    ('rank', 'projection'),
    [
        (np.inf, 0),
        (np.array([np.inf]), np.array([0])),
        (np.array([2.0, np.inf]), np.array([1.0, 0.0])),
        (-np.inf, 0),
        (2, np.inf),
        (np.array([3.0]), np.array([np.inf])),
        (np.nan, 0),
        (2.5, 0),
    ],
)
def test_an_infinite_or_fractional_input_is_not_a_whole_number(rank, projection):
    """``mod(Inf,1)`` is NaN in the reference, so an infinite rank or projection is refused with the same message."""

    with pytest.raises(ValueError, match=WHOLE_NUMBER_MESSAGE):
        lm2lin(rank, projection)


def test_the_other_clauses_keep_their_messages():
    """A projection above the rank, a negative rank and mismatched shapes are each refused with its message."""

    with pytest.raises(ValueError, match='unacceptable projection number.'):
        lm2lin(1, 2)
    with pytest.raises(ValueError, match='unacceptable projection number.'):
        lm2lin(-1, 0)
    with pytest.raises(ValueError, match='array dimensions are inconsistent.'):
        lm2lin(np.array([1, 2]), np.array([0]))
