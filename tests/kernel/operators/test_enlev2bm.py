"""Parity tests for kernel/operators/enlev2bm.py.

Ground truth is MATLAB R2025b: `enlev2bm` run for every level of a 3-, 4- and
5-level mode with the state list and every coefficient printed to 17
significant figures, plus the reconstruction identity from
`examples/fundamentals/operator_tests/commutation_7.m`.

The whole body is three lines and one of them is an index shift: `lvl_num` is
a MATLAB SUBSCRIPT, so it becomes `lvl_num - 1` here, while the `states`
output is a Spinach basis index and is 0-based on both sides. The two
conventions sit two lines apart. TestIndexBase pins the argument end: if the
shift were dropped, `enlev2bm(3,1)` would project level 2 and
`enlev2bm(3,3)` would raise IndexError; if the ARGUMENT were rebased instead,
`enlev2bm(3,1)` would raise from the grumble and `enlev2bm(3,0)` would be
accepted.

What is deliberately NOT pinned is which zero-valued states survive `oper2bm`'s
absolute 10*eps cut. The projector onto a level has an exact zero on every
diagonal monomial below that level, and round-off lifts some of those zeros
over the cut: MATLAB keeps two at `enlev2bm(5,5)`, with coefficients of
3.18e-15 and 3.39e-15, and which ones `enlev2bm` keeps depends on the
factorisation scipy's default solve picks. So the five-level lists are
compared on the states that carry the expansion.

Coverage: SCOPE31-PARTIAL — pins the projector index base, the coefficients
against MATLAB, the reconstruction identity and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import boson_mono, enlev2bm, lin2kq, weyl

# enlev2bm(3,2) through MATLAB R2025b
ENLEV_3_2_STATES = [4, 8]
ENLEV_3_2_COEFFS = [1.0000000000000004, -1.0000000000000004]

# enlev2bm(4,1) through MATLAB R2025b
ENLEV_4_1_STATES = [0, 4, 11, 15]
ENLEV_4_1_COEFFS = [
    0.99999999999999489,
    -0.99999999999999045,
    0.49999999999999278,
    -0.16666666666666358,
]

# enlev2bm(5, lvl) state lists through MATLAB R2025b, levels 1 to 5. The lists
# of levels 2 to 5 also hold states whose exact coefficient is zero
ENLEV_5_STATES = {
    1: [0, 4, 12, 20, 24],
    2: [0, 4, 12, 20, 24],
    3: [0, 4, 12, 20, 24],
    4: [4, 12, 20, 24],
    5: [4, 12, 24],
}

# The indices of c^k a^k at five levels, k = 0 to 4: the only bosonic
# monomials on which a diagonal operator has a component
DIAGONAL_MONOMIALS_5 = [0, 4, 12, 20, 24]


def reconstruct(nlevels, states, coeffs):
    """Sum coeffs[n] * B[states[n]], the identity commutation_7.m asserts."""
    b = boson_mono(nlevels)
    out = np.zeros((nlevels, nlevels), dtype=complex)
    for n in range(len(states)):
        out = out + coeffs[n] * b[states[n]].toarray()
    return out


def projector(nlevels, lvl_num):
    """The operator enlev2bm is supposed to expand, 1-based lvl_num."""
    p = np.zeros((nlevels, nlevels))
    p[lvl_num - 1, lvl_num - 1] = 1.0
    return p


class TestThroughLin2kq:
    """The header tells a caller to read `states` with lin2kq, so that route must reach the projector."""

    @pytest.mark.parametrize('lvl_num', [1, 2, 3, 4])
    def test_the_monomials_lin2kq_names_sum_to_the_projector(self, lvl_num):
        nlevels = 4
        states, coeffs = enlev2bm(nlevels, lvl_num)
        k_index, q_index = lin2kq(nlevels, states, 0)
        weyl_ops = weyl(nlevels)
        creation = weyl_ops['c'].toarray()
        annihilation = weyl_ops['a'].toarray()
        total = np.zeros((nlevels, nlevels), dtype=complex)
        for n in range(len(states)):
            total = total + coeffs[n] * (
                np.linalg.matrix_power(creation, int(k_index[n]))
                @ np.linalg.matrix_power(annihilation, int(q_index[n]))
            )
        assert np.allclose(total, projector(nlevels, lvl_num), rtol=0, atol=1e-12)


class TestIndexBase:
    """`lvl_num` stays 1-based in the API and becomes 0-based on the subscript."""

    def test_level_one_is_the_empty_mode(self):
        # weyl's number operator has its 0 eigenvalue in the first row, so
        # lvl_num == 1 is the vacuum. Drop the -1 and this reconstructs
        # diag(0,1,0) instead.
        states, coeffs = enlev2bm(3, 1)
        assert np.allclose(reconstruct(3, states, coeffs), np.diag([1.0, 0.0, 0.0]), rtol=0, atol=1e-11)

    def test_top_level_is_reachable(self):
        # lvl_num == nlevels must be valid. Without the -1 the subscript
        # would run off the end of the projector.
        states, coeffs = enlev2bm(3, 3)
        assert np.allclose(reconstruct(3, states, coeffs), np.diag([0.0, 0.0, 1.0]), rtol=0, atol=1e-11)

    def test_the_argument_itself_is_not_rebased(self):
        # 0 must be rejected and nlevels must be accepted -- the opposite of
        # what a 0-based argument convention would give.
        with pytest.raises(ValueError):
            enlev2bm(4, 0)
        assert enlev2bm(4, 4)[0].size > 0

    @pytest.mark.parametrize('lvl_num', [1, 2, 3, 4])
    def test_every_level_of_a_four_level_mode(self, lvl_num):
        states, coeffs = enlev2bm(4, lvl_num)
        assert np.allclose(reconstruct(4, states, coeffs), projector(4, lvl_num), rtol=0, atol=1e-10)

    def test_the_levels_are_distinct_operators(self):
        # Guards the tests above against a body that returned the same
        # projector whatever lvl_num it was given.
        rebuilt = []
        for lvl_num in range(1, 5):
            states, coeffs = enlev2bm(4, lvl_num)
            rebuilt.append(reconstruct(4, states, coeffs))
        for n in range(4):
            for k in range(n + 1, 4):
                assert not np.allclose(rebuilt[n], rebuilt[k], atol=1e-6)


class TestAgainstMatlab:
    """State list and coefficients against the R2025b print-out."""

    def test_three_level_second_level_states(self):
        states, _ = enlev2bm(3, 2)
        assert states.tolist() == ENLEV_3_2_STATES

    def test_three_level_second_level_coeffs(self):
        _, coeffs = enlev2bm(3, 2)
        assert np.allclose(coeffs, ENLEV_3_2_COEFFS, rtol=0, atol=1e-12)

    def test_four_level_first_level_states(self):
        states, _ = enlev2bm(4, 1)
        assert states.tolist() == ENLEV_4_1_STATES

    def test_four_level_first_level_coeffs(self):
        _, coeffs = enlev2bm(4, 1)
        assert np.allclose(coeffs, ENLEV_4_1_COEFFS, rtol=0, atol=1e-11)

    @pytest.mark.parametrize('lvl_num', [1, 2, 3, 4, 5])
    def test_five_level_state_lists(self, lvl_num):
        # The projector onto level m+1 carries the diagonal monomials from the m-th on.
        # Which exact zeros below them round-off lifts over oper2bm's 10*eps cut varies,
        # so the comparison drops them: 1e-10 is far above round-off, far below 1/24
        carried = DIAGONAL_MONOMIALS_5[lvl_num - 1 :]
        expected = [state for state in ENLEV_5_STATES[lvl_num] if state in carried]
        states, coeffs = enlev2bm(5, lvl_num)

        # A direct solve returns an exact zero off the diagonal monomials
        assert set(states.tolist()) <= set(DIAGONAL_MONOMIALS_5)
        assert states[np.abs(coeffs) > 1e-10].tolist() == expected

    def test_the_meaningful_coefficient_of_the_top_five_level_state(self):
        # The state list at (5,5) is not reproducible; this number is.
        states, coeffs = enlev2bm(5, 5)
        assert 24 in states.tolist()
        assert abs(coeffs[states.tolist().index(24)]) == pytest.approx(0.041666666666666664, abs=1e-12)


class TestProjectorProperties:
    """What the reconstructed operator has to be."""

    @pytest.mark.parametrize('nlevels,lvl_num', [(2, 1), (2, 2), (3, 1), (3, 3), (5, 3)])
    def test_reconstruction_is_idempotent_and_rank_one(self, nlevels, lvl_num):
        states, coeffs = enlev2bm(nlevels, lvl_num)
        p = reconstruct(nlevels, states, coeffs)
        assert np.allclose(p @ p, p, rtol=0, atol=1e-9)
        assert np.trace(p) == pytest.approx(1.0, abs=1e-9)


class TestGrumble:
    """Rejections, matching enlev2bm.m's grumble."""

    @pytest.mark.parametrize('bad', [0, -1, 'three', None, [3], np.array([3, 4])])
    def test_bad_nlevels_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            enlev2bm(bad, 1)

    @pytest.mark.parametrize('bad', [0, -1, 5, 'two', None, [2], 2.5, np.array([2, 3])])
    def test_bad_level_number_rejected(self, bad):
        with pytest.raises(ValueError, match='bosonic energy level does not exist'):
            enlev2bm(4, bad)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan')])
    def test_non_finite_nlevels_rejected(self, bad):
        # R2025b rejects these from the BODY (zeros(Inf,Inf) raises 'NaN and Inf not
        # allowed.'), so the rejection set matches though the message differs; int()
        # must not be reached, or CPython's OverflowError would be raised instead
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            enlev2bm(bad, 1)

    def test_infinite_level_number_rejected_by_the_matlab_grumble_itself(self):
        # lvl_num > nlevels catches Inf in enlev2bm.m's own grumble, and
        # R2025b answers exactly this message.
        with pytest.raises(ValueError, match='bosonic energy level does not exist'):
            enlev2bm(3, float('inf'))

    def test_nan_level_number_rejected(self):
        # NaN slips past both of the .m's comparisons and dies at the
        # subscript instead, with 'Array indices must be positive integers
        # or logical values'. Same rejection, different message.
        with pytest.raises(ValueError, match='bosonic energy level does not exist'):
            enlev2bm(3, float('nan'))

    def test_fractional_arguments_are_never_floored(self):
        # MATLAB rejects both from the BODY -- zeros() refuses a fractional
        # size and a fractional subscript is an error -- so enlev2bm must
        # reject them too rather than let int() quietly round them down.
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            enlev2bm(3.5, 1)
        with pytest.raises(ValueError, match='bosonic energy level does not exist'):
            enlev2bm(4, 3.5)

    def test_float_valued_integers_are_accepted(self):
        # MATLAB has no integer literal type: zeros(3.0,3.0) is legal there.
        states, coeffs = enlev2bm(3.0, 2.0)
        assert np.allclose(reconstruct(3, states, coeffs), np.diag([0.0, 1.0, 0.0]), rtol=0, atol=1e-11)


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('nlevels', [np.array([3]), np.array([[3]]), np.array(3), np.array([3.0])])
    @pytest.mark.parametrize('lvl_num', [np.array([2]), np.array([[2]]), np.array(2), np.array([2.0])])
    def test_size_one_arguments_give_the_matlab_expansion(self, nlevels, lvl_num):
        # R2025b: enlev2bm([3],[2]) gives states [4 8]. Both arguments must reach the
        # BODY coerced: a size-one array left as nlevels or lvl_num would broadcast
        # into the 2-D assignment rather than address one element
        states, coeffs = enlev2bm(nlevels, lvl_num)
        assert states.tolist() == ENLEV_3_2_STATES
        assert np.allclose(coeffs, ENLEV_3_2_COEFFS, rtol=0, atol=1e-13)

    def test_the_projector_is_still_rank_one(
        self,
    ):
        # A 1x1 array that passed the grumble and then broadcast would set the whole
        # projector to 1 rather than one diagonal element, which the state list alone
        # need not show
        states, coeffs = enlev2bm(np.array([3]), np.array([2]))
        p = reconstruct(3, states, coeffs)
        assert np.allclose(p, np.diag([0.0, 1.0, 0.0]), rtol=0, atol=1e-11)
