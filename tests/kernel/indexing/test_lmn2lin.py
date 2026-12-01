"""Tests for kernel/indexing/lmn2lin.py: the index formula and the whole-number check of its input.

The index is the zero-based form of the reference's formula, so the Wigner functions are numbered from 0 in order of
increasing rank, then decreasing M, then decreasing N.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lmn2lin

WHOLE_NUMBER_MESSAGE = 'all elements of the inputs must be real integers.'


def test_the_wigner_functions_of_the_first_three_ranks_are_numbered_in_order():
    """Identity: ranks 0, 1 and 2 hold 1, 9 and 25 functions, and walking them in order gives 0 to 34."""

    ranks, left, right = [], [], []
    for rank in range(3):
        for projection_m in range(rank, -rank - 1, -1):
            for projection_n in range(rank, -rank - 1, -1):
                ranks.append(rank)
                left.append(projection_m)
                right.append(projection_n)
    assert np.array_equal(lmn2lin(np.array(ranks), np.array(left), np.array(right)), np.arange(35))


def test_a_float_that_holds_a_whole_number_gives_what_the_integer_gives():
    """The reference tests ``mod(x,1)``, not the class, so a whole float is accepted."""

    with_floats = lmn2lin(np.array([2.0, 1.0]), np.array([1.0, 0.0]), np.array([-1.0, 1.0]))
    assert np.array_equal(with_floats, lmn2lin(np.array([2, 1]), np.array([1, 0]), np.array([-1, 1])))


@pytest.mark.parametrize(
    ('rank', 'left', 'right'),
    [
        (np.inf, 0, 0),
        (np.array([np.inf]), np.array([0]), np.array([0])),
        (-np.inf, 0, 0),
        (2, np.inf, 0),
        (2, 0, np.inf),
        (np.array([2.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, -np.inf])),
        (np.nan, 0, 0),
        (2, 0.5, 0),
    ],
)
def test_an_infinite_or_fractional_input_is_not_a_whole_number(rank, left, right):
    """``mod(Inf,1)`` is NaN in the reference, so an infinite argument is refused, not turned into NaN."""

    with pytest.raises(ValueError, match=WHOLE_NUMBER_MESSAGE):
        lmn2lin(rank, left, right)


def test_the_projection_clauses_keep_their_messages():
    """A projection above the rank is refused with the message that names it."""

    with pytest.raises(ValueError, match='unacceptable M projection number.'):
        lmn2lin(1, 2, 0)
    with pytest.raises(ValueError, match='unacceptable N projection number.'):
        lmn2lin(1, 0, 2)
