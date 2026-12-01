"""Inadmissible-parity tests for kernel/utilities/clebsch_gordan.py.

The three zero-test stages let through indices of inconsistent kinds: a rank
with a projection of the other kind, or three ranks with a half-integer sum.
No angular momentum state has such indices and clebsch_gordan.m's header
promises zero for them, but the factorials in the coefficient are defined only
at integers, so rounding the half-integer arguments would return a number
that is no coefficient at all.

Two things are checked here:

  * every combination of the four sums a+b+c, a+alp, b+bet and c+gam that can
    fail together gives zero, and wigner_3j inherits that; and

  * admissible coefficients are untouched, against exact textbook values and a
    Mathematica reference table.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described above. It
is not full coverage of src/spintropy/kernel/utilities/clebsch_gordan.py.
"""

from __future__ import annotations

from decimal import Decimal, getcontext, localcontext

import numpy as np
import pytest
from scipy.io import loadmat

from spintropy import clebsch_gordan, wigner_3j
from spintropy.demodata import demodata_path


# Arguments are L, M, L1, M1, L2, M2, that is c, gam, a, alp, b, bet. Because
# gam=alp+bet, an even number of the four sums is half-integer, so these seven
# are every combination there is, and each one passes all three zero tests.
INADMISSIBLE_INDICES = [
    pytest.param(0.5, 0, 0.5, 0.5, 0.5, -0.5, id='total_and_c_projection'),
    pytest.param(1, 0, 0.5, 0, 0.5, 0, id='a_and_b_projections'),
    pytest.param(1, 1, 1, 0.5, 0.5, 0.5, id='total_and_a_projection'),
    pytest.param(1, 1, 0.5, 0.5, 1, 0.5, id='total_and_b_projection'),
    pytest.param(1, 0.5, 1, 0.5, 1, 0, id='a_and_c_projections'),
    pytest.param(1, 0.5, 1, 0, 1, 0.5, id='b_and_c_projections'),
    pytest.param(0.5, 0, 0.5, 0, 0.5, 0, id='all_four'),
]

# Standard tables, Condon-Shortley phase: |3/2,1/2> in the product basis of a
# rank 1 and a rank 1/2 state, and the singlet of two rank 1/2 states.
ADMISSIBLE_COEFFICIENTS = [
    pytest.param(1.5, 0.5, 1, 0, 0.5, 0.5, np.sqrt(2 / 3), id='quartet_m0'),
    pytest.param(1.5, 0.5, 1, 1, 0.5, -0.5, np.sqrt(1 / 3), id='quartet_m1'),
    pytest.param(0, 0, 0.5, 0.5, 0.5, -0.5, np.sqrt(1 / 2), id='singlet_up_down'),
    pytest.param(0, 0, 0.5, -0.5, 0.5, 0.5, -np.sqrt(1 / 2), id='singlet_down_up'),
]


@pytest.mark.parametrize('rank, projection, rank_1, projection_1, rank_2, projection_2', INADMISSIBLE_INDICES)
def test_inadmissible_parities_give_zero(rank, projection, rank_1, projection_1, rank_2, projection_2):
    """The header's promise, for inputs that pass the three zero-test stages."""
    assert clebsch_gordan(rank, projection, rank_1, projection_1, rank_2, projection_2) == 0


def test_wigner_3j_inherits_the_parity_rejection():
    """Three half-integer ranks cannot couple to a rotational scalar."""
    assert wigner_3j(0.5, 0.5, 0.5, -0.5, 0.5, 0) == 0


@pytest.mark.parametrize(
    'rank, projection, rank_1, projection_1, rank_2, projection_2, expected', ADMISSIBLE_COEFFICIENTS
)
def test_half_integer_coefficients_are_not_rejected(
    rank, projection, rank_1, projection_1, rank_2, projection_2, expected
):
    """Half-integer indices of consistent kinds still give their coefficient."""
    computed = clebsch_gordan(rank, projection, rank_1, projection_1, rank_2, projection_2)
    assert computed == pytest.approx(expected, rel=4 * np.finfo(float).eps)


@pytest.mark.parametrize('rank_1, rank_2', [(0.5, 0.5), (1, 0.5), (1, 1), (1.5, 1), (2, 1.5)])
def test_completeness_over_every_half_integer_total_rank(rank_1, rank_2):
    """The squares over all L of a product state sum to one, so no wrong-kind L can add to them.

    The identity holds whatever the code does inside: L runs over the whole
    half-integer grid, on which only the ranks of the right kind may contribute.
    """
    grid = np.arange(0, 2 * (rank_1 + rank_2) + 1) / 2
    for projection_1 in np.arange(-rank_1, rank_1 + 1):
        for projection_2 in np.arange(-rank_2, rank_2 + 1):
            projection = projection_1 + projection_2
            squares = [
                clebsch_gordan(rank, projection, rank_1, projection_1, rank_2, projection_2) ** 2 for rank in grid
            ]
            assert sum(squares) == pytest.approx(1, abs=8 * np.finfo(float).eps)


def test_a_sample_of_the_mathematica_table_is_reproduced():
    """Every hundredth row of the reference table, to the 2*eps its example asks."""
    table = loadmat(demodata_path('mat', 'cg_test_table_small.mat'))['cg_test_table']
    for row in table[::100]:
        assert abs(clebsch_gordan(*row[:6]) - row[6]) < 2 * np.finfo(float).eps


def test_the_callers_decimal_context_is_left_as_it_was():
    """java.math.BigDecimal takes a scale per division and leaves no state: a caller's precision survives the call."""
    with localcontext() as caller_context:
        caller_context.prec = 11
        coefficient = clebsch_gordan(2, 0, 1, 0, 1, 0)
        assert getcontext().prec == 11
        assert Decimal(1) / Decimal(3) == Decimal('0.33333333333')
    assert coefficient == pytest.approx(np.sqrt(2 / 3), abs=2 * np.finfo(float).eps)


def test_a_low_precision_in_the_caller_does_not_reach_the_coefficient():
    """The coefficient is computed at its own precision, whatever the caller's: one double at 3 digits and at 200."""
    with localcontext() as caller_context:
        caller_context.prec = 3
        at_three_digits = clebsch_gordan(40, 2, 25, 1, 15, 1)
    with localcontext() as caller_context:
        caller_context.prec = 200
        at_two_hundred_digits = clebsch_gordan(40, 2, 25, 1, 15, 1)
    assert at_three_digits == at_two_hundred_digits != 0
