"""Tests for src/spintropy/kernel/indexing/lin2lm.py.

Spinach's linear index runs through the ranks in order, and through each rank's
projections from +L down to -L. That order is written out below, and the inverse
is held to lm2lin, which is a separate function.

Coverage: SCOPE31-PARTIAL -- the conversion and its inverse, not the grumble.
"""

from __future__ import annotations

import numpy as np

from spintropy import lin2lm, lm2lin


def test_the_first_states_come_in_spinach_s_order():
    ang_mom, proj = lin2lm(np.arange(9))
    np.testing.assert_array_equal(ang_mom, [0, 1, 1, 1, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(proj, [0, 1, 0, -1, 2, 1, 0, -1, -2])


def test_it_inverts_lm2lin_with_integer_labels_in_range():
    indices = np.arange(5000)
    ang_mom, proj = lin2lm(indices)
    assert np.issubdtype(ang_mom.dtype, np.integer)
    assert np.issubdtype(proj.dtype, np.integer)
    assert np.all(np.abs(proj) <= ang_mom)
    np.testing.assert_array_equal(lm2lin(ang_mom, proj), indices)


def test_a_perfect_square_starts_its_rank_at_the_top_projection():
    """The square root is exact there, so truncation must not fall to the rank below."""

    ang_mom, proj = lin2lm(np.arange(1, 60) ** 2)
    np.testing.assert_array_equal(ang_mom, np.arange(1, 60))
    np.testing.assert_array_equal(proj, np.arange(1, 60))
