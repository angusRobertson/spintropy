"""Tests for kernel/conventions/transforms/stev2sph.py, to rank 12.

The scaling table is checked against two things that are not the table.

1. The identity the function exists to satisfy. For real Stevens coefficients
   B_kq in increasing order of projection q=-k..k, and the spherical
   coefficients it returns in decreasing order of projection m=k..-k,

       sum_q  Bstev[q+k] * stevens(mult, k, q)  ==  sum_m  Bsph[k-m] * irr_sph_ten(mult, k)[k-m]

   as matrices, for any spin whose multiplicity is at least k+1. Both operator
   sets come from their own modules -- stevens.py carries the Ryabov integer
   table and irr_sph_ten.py the Racah lowering -- so a wrong entry anywhere in
   the table breaks the identity at its rank and projection. The orderings are
   the ones stated in the stev2sph header, confirmed on the published ranks 1 to
   6 before being relied on for 7 to 12.

2. The closed form the header of stev2sph.m states for the squared factors,
   2^(k-2)*P(k,q)/C(k,q)^2 for q>0 and 2^k*P(k,0)/C(k,0)^2 for q=0, evaluated
   here in exact rational arithmetic from stevens.py's coefficient table. For
   ranks 7 to 12 stev2sph's factor must be the correctly rounded square root of
   that rational to the bit, which is what MATLAB's sqrt of the same rational
   literal gives; ranks 1 to 6 are written as surds and agree to rounding.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import irr_sph_ten, stev2sph, stevens
from spintropy.kernel.operators.stevens import _STEVENS_C

# Every rank the function supports
RANKS = list(range(1, 13))

# Multiplicities for the operator identity: 13 is the smallest that carries rank 12
MULTS = [13, 16]


def dense(matrix):
    """A dense copy of a dense or sparse operator."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def stevens_sum(mult, k, b_stev):
    """sum_q Bstev[q+k] * O_kq, with Bstev in increasing order of projection."""

    return sum(b_stev[q + k] * dense(stevens(mult, k, q)) for q in range(-k, k + 1))


def spherical_sum(mult, k, b_sph):
    """sum_m Bsph[k-m] * T_km, with Bsph and irr_sph_ten both in decreasing order of projection."""

    tensors = irr_sph_ten(mult, k)
    return sum(b_sph[k - m] * dense(tensors[k - m]) for m in range(k, -k - 1, -1))


def closed_form(k, q):
    """The header's squared scaling factor for rank k and projection |q|, as an exact rational."""

    product = 1
    for p in range(q + 1, k + 1):
        product *= (k + p) * (k - p + 1)
    coefficient = _STEVENS_C[k][q] * (2 if (k % 2 == 0 and q % 2 == 1) else 1)
    power = Fraction(2) ** (k if q == 0 else k - 2)
    return power * product / coefficient**2


def table_factor(k, j):
    """stev2sph's a{k}(j) for 0-based position j, read out through a unit Stevens vector.

    Row j of the transformation matrix holds a{k}(j) on the diagonal and on the
    antidiagonal, each times a unit phase, so the largest magnitude in the
    transformed unit vector is the factor itself -- exactly, since the matrix
    product adds only exact zeros to it.
    """

    unit = np.zeros(2 * k + 1)
    unit[j] = 1.0
    return float(np.max(np.abs(stev2sph(k, unit))))


# ---------------------------------------------------------------------------
# The Stevens-to-spherical identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mult', MULTS)
@pytest.mark.parametrize('k', RANKS)
def test_the_stevens_expansion_equals_the_spherical_expansion(k, mult):
    """Random real Stevens coefficients give the same operator in both bases, at every rank."""

    b_stev = np.random.default_rng(100 * k + mult).standard_normal(2 * k + 1)

    stevens_side = stevens_sum(mult, k, b_stev)
    spherical_side = spherical_sum(mult, k, stev2sph(k, b_stev))

    np.testing.assert_allclose(spherical_side, stevens_side, rtol=0, atol=1e-9 * np.max(np.abs(stevens_side)))


@pytest.mark.parametrize('k', RANKS)
def test_every_projection_maps_to_its_own_pair_of_tensors(k):
    """One Stevens operator at a time, so a wrong factor is pinned to its projection, not averaged away.

    O_kq with q != 0 lands on T_k,+q and T_k,-q only, and O_k0 on T_k0 only;
    no other tensor may appear.
    """

    mult = 13
    tensors = irr_sph_ten(mult, k)
    for q in range(-k, k + 1):
        unit = np.zeros(2 * k + 1)
        unit[q + k] = 1.0
        b_sph = stev2sph(k, unit)

        operator = dense(stevens(mult, k, q))
        rebuilt = sum(b_sph[k - m] * dense(tensors[k - m]) for m in range(k, -k - 1, -1))
        np.testing.assert_allclose(rebuilt, operator, rtol=0, atol=1e-9 * np.max(np.abs(operator)))

        support = {k - m for m in (q, -q)}
        assert all(b_sph[j] == 0 for j in range(2 * k + 1) if j not in support)


@pytest.mark.parametrize('k', RANKS)
def test_the_spherical_coefficients_describe_a_hermitian_operator(k):
    """Real Stevens coefficients describe a Hermitian operator, so B_k,-m == (-1)^m * conj(B_km).

    That follows from T_k,-m == (-1)^m * T_km', and checks the phases of the
    transformation independently of the factors.
    """

    b_sph = stev2sph(k, np.random.default_rng(k).standard_normal(2 * k + 1))

    for m in range(1, k + 1):
        assert b_sph[k + m] == pytest.approx((-1) ** m * np.conj(b_sph[k - m]), rel=1e-15, abs=0.0)


# ---------------------------------------------------------------------------
# The scaling table against the header's closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('k', range(7, 13))
def test_the_new_ranks_are_the_square_roots_of_the_closed_form_to_the_bit(k):
    """Ranks 7-12: a{k} == sqrt(the header's rational), bitwise, at every projection.

    Python's int/int is correctly rounded, as is MATLAB's division of two
    exactly representable doubles, and both square roots are IEEE; so this is
    the value MATLAB's `sqrt([... 28742418432/146289025 ...])` produces, and a
    transcription slip in any digit of the table fails here.
    """

    for j in range(2 * k + 1):
        expected = float(np.sqrt(float(closed_form(k, abs(j - k)))))
        assert table_factor(k, j) == expected, f'rank {k}, projection {j - k}'


@pytest.mark.parametrize('k', range(1, 7))
def test_the_published_ranks_obey_the_same_closed_form(k):
    """Ranks 1-6, written as surds from the 1985 paper, agree with the same expression to rounding.

    This is the header's claim that the formula 'reproduces the published ranks
    1 to 6', and it is what licenses trusting the formula for 7 to 12.
    """

    for j in range(2 * k + 1):
        expected = float(np.sqrt(float(closed_form(k, abs(j - k)))))
        assert table_factor(k, j) == pytest.approx(expected, rel=1e-15, abs=0.0), f'rank {k}, projection {j - k}'


@pytest.mark.parametrize('k', RANKS)
def test_the_table_is_symmetric_in_the_projection(k):
    """a{k} is a palindrome: the factor for +q and for -q is the same number."""

    factors = [table_factor(k, j) for j in range(2 * k + 1)]

    assert factors == factors[::-1]


def test_the_rank_nine_denominators_come_from_the_ryabov_table():
    """The header's remark about rank 9: stevens.py carries 725700 at |q|=1 and 2.

    725700 = 2^2 * 3 * 5^2 * 41 * 59, so its square brings 41^2 and 59^2 into
    the denominators of the rank-9 factors; the 146289025 in the table is
    (5 * 41 * 59)^2. Recorded so that a later 'correction' of either table
    breaks this test rather than silently breaking the identity above.
    """

    assert _STEVENS_C[9][1] == 725700
    assert _STEVENS_C[9][2] == 725700
    assert closed_form(9, 1) == Fraction(2529332822016, 146289025)
    assert closed_form(9, 2) == Fraction(28742418432, 146289025)
    assert 146289025 == (5 * 41 * 59) ** 2


# ---------------------------------------------------------------------------
# Output shape and type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('k', RANKS)
def test_the_output_is_a_complex_vector_of_two_k_plus_one(k):
    """A one-dimensional complex array of 2k+1 elements, whatever the shape of the real input."""

    column = stev2sph(k, np.ones((2 * k + 1, 1)))
    flat = stev2sph(k, [1.0] * (2 * k + 1))

    assert column.shape == (2 * k + 1,)
    assert np.iscomplexobj(column)
    np.testing.assert_array_equal(column, flat)


# ---------------------------------------------------------------------------
# grumble
# ---------------------------------------------------------------------------

K_MESSAGE = '^k must be a real integer between 1 and 12\\.$'
BKQ_MESSAGE = '^Bkq must be a column vector with 2\\*k\\+1 real elements\\.$'


@pytest.mark.parametrize('k', [0, 13, -1, 6.5, np.inf, np.nan, 1j, '7', None, True, np.bool_(True)])
def test_bad_ranks_are_refused(k):
    """stev2sph.m's first check, with the new upper limit of 12 in the message.

    A logical is not numeric in MATLAB, so True is refused with the same
    message; Python's bool is an int, which is why it has to be named.
    """

    with pytest.raises(ValueError, match=K_MESSAGE):
        stev2sph(k, np.zeros(3))


@pytest.mark.parametrize('k', [12, 12.0, np.int64(12), np.float64(7)])
def test_integer_valued_ranks_up_to_twelve_are_accepted(k):
    """mod(k,1)==0 is the MATLAB test, so an integer-valued float is a valid rank.

    The body uses the rank as an int, since np.ones(12.0) would raise a
    TypeError; see DIV: e52b0bcd728842e0021f3c.
    """

    assert stev2sph(k, np.zeros(2 * int(k) + 1)).shape == (2 * int(k) + 1,)


@pytest.mark.parametrize(
    'Bkq',
    [
        np.zeros(24),
        np.zeros(26),
        np.array([1j] + [0.0] * 24),
        np.array([np.nan] + [0.0] * 24),
        np.array([np.inf] + [0.0] * 24),
        np.array(['a'] * 25),
    ],
)
def test_bad_coefficient_vectors_are_refused(Bkq):
    """stev2sph.m's second check, at rank 12."""

    with pytest.raises(ValueError, match=BKQ_MESSAGE):
        stev2sph(12, Bkq)
