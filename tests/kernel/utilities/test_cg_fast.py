"""Tests for kernel/utilities/cg_fast.py: known coefficients, and the whole-number rule on the factorial arguments.

The coefficients below are the textbook values for two spins 1/2 coupled to total spin 0 and 1.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cg_fast


def test_two_spin_half_particles_couple_to_the_textbook_coefficients():
    """The singlet and the triplet of two spins 1/2 have coefficients of 1/sqrt(2) and 1."""

    assert cg_fast(0, 0, 0.5, 0.5, 0.5, -0.5) == pytest.approx(np.sqrt(0.5), rel=1e-12)
    assert cg_fast(0, 0, 0.5, -0.5, 0.5, 0.5) == pytest.approx(-np.sqrt(0.5), rel=1e-12)
    assert cg_fast(1, 0, 0.5, 0.5, 0.5, -0.5) == pytest.approx(np.sqrt(0.5), rel=1e-12)
    assert cg_fast(1, 1, 0.5, 0.5, 0.5, 0.5) == pytest.approx(1.0, rel=1e-12)


def test_inadmissible_indices_give_zero():
    """The header promises zero for indices that fail the zero tests."""

    assert cg_fast(1, 1, 0.5, 0.5, 0.5, -0.5) == 0.0


@pytest.mark.parametrize(
    'indices',
    [
        (1, 1, 1, 0.5, 1, 0.5),
        (1, 0.5, 1, 0.5, 1, 0),
    ],
)
def test_a_mixed_parity_pair_is_refused_where_the_reference_refuses(indices):
    """Reaching a half-integer factorial argument is an error in the reference's logfactorial, not a complex number."""

    with pytest.raises(ValueError, match='elements of n must be non-negative integers.'):
        cg_fast(*indices)


def test_mixed_parity_in_the_other_pair_is_refused_too():
    """Measured in R2025b: cg_fast(1,1,0.5,0.5,1,0.5) raises from logfactorial."""

    with pytest.raises(ValueError, match='elements of n must be non-negative integers.'):
        cg_fast(1, 1, 0.5, 0.5, 1, 0.5)


def test_mixed_parity_that_the_zero_tests_stop_gives_zero():
    """Measured in R2025b: M is not M1+M2 here, so no factorial is reached and the answer is 0."""

    assert cg_fast(1, 1, 1, 0.5, 1, 0) == 0.0


@pytest.mark.parametrize(
    ('indices', 'expected'),
    [
        ((1.5, 0.5, 1, 0, 0.5, 0.5), 0.816496580927726),
        ((0.5, 0.5, 1, 0, 0.5, 0.5), -0.577350269189626),
        ((2, 1, 1, 1, 1, 0), 0.707106781186547),
    ],
)
def test_half_integer_coefficients_reach_the_values_the_reference_prints(indices, expected):
    """Measured in R2025b, to the 15 digits printed."""

    assert cg_fast(*indices) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(('rank_1', 'rank_2'), [(0.5, 0.5), (1, 0.5), (1.5, 1), (2, 1.5)])
def test_the_coefficients_of_a_product_state_are_complete(rank_1, rank_2):
    """Identity: the squares over the allowed total ranks of any product state sum to one, half-integers included."""

    total_ranks = np.arange(abs(rank_1 - rank_2), rank_1 + rank_2 + 1)
    for projection_1 in np.arange(-rank_1, rank_1 + 1):
        for projection_2 in np.arange(-rank_2, rank_2 + 1):
            projection = projection_1 + projection_2
            squares = [
                cg_fast(rank, projection, rank_1, projection_1, rank_2, projection_2) ** 2 for rank in total_ranks
            ]
            assert sum(squares) == pytest.approx(1.0, abs=1e-12)
