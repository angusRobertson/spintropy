"""The deuteron-pair state constructor and its nargout ladder.

Target: src/spintropy/kernel/states/deut_pair.py

`deut_pair.m` gates four of its five output blocks on nargout, all inside the
9x9 irreducible-spherical-tensor double loop. `deut_pair` carries the four
gates as one ordered parameter, `n_outputs`, because this is the only kernel
source that exceeds the three-flag soft budget, and a function that wants four
flags wants a level.

The claims pinned here are the four the gates have to make true at once:

- **the arity is five on every level.** That is fixed arity.
- **a rung the level did not reach comes back None**, not an empty list and not
  the cell of numeric zeros the `.m` initialises its outputs to. `None` turns a
  caller who forgot to ask into a TypeError instead of a plausible zero.
- **a rung the level DID reach is identical to what level 5 gives**, entry for
  entry. The gate must change whether the work happens and nothing else.
- **the gate genuinely skips the work.** Asserted by counting `np.dot` calls,
  which is exact rather than a timing: the ladder is 1, 4, 9, 13 and 21 trace
  coefficients per iteration over 81 iterations, and nothing else in the call
  chain calls `np.dot`.

The census behind the default: 7 of the 9 call sites in either tree ask for
three outputs and 2 ask for five, so level 3 reproduces upstream everywhere.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.states.deut_pair import deut_pair
from spintropy.kernel.states.deut_pair_levels import DeutPairOutputs
from spintropy.tests.lib.test_spin_system import test_spin_system

# Every (n, k) pair of the 9x9 irreducible spherical tensor double loop
ITERATIONS = 81

# With options['dephasing'] == 1 a pair is kept iff M1 == 0 AND M2 == 0, and three of the nine spin-1 tensors carry
# M == 0, so 3*3 = 9 of the 81 pairs survive. A filter that skipped only pairs with BOTH indices non-zero would keep
# 45, which is what makes this line a mutation test
DEPHASED_ITERATIONS = 9

# Trace coefficients evaluated per surviving iteration, cumulative up the
# ladder: S alone, then +3 triplet populations, +5 quintet populations,
# +4 triplet coherences, +8 quintet coherences.
COEFFICIENTS_PER_ITERATION = {
    DeutPairOutputs.SINGLET_POPULATION: 1,
    DeutPairOutputs.TRIPLET_POPULATIONS: 4,
    DeutPairOutputs.QUINTET_POPULATIONS: 9,
    DeutPairOutputs.TRIPLET_COHERENCES: 13,
    DeutPairOutputs.QUINTET_COHERENCES: 21,
}

# Which output slots a level fills. Index 0 is S, which is ungated in the .m.
FILLED_SLOTS = {
    DeutPairOutputs.SINGLET_POPULATION: 1,
    DeutPairOutputs.TRIPLET_POPULATIONS: 2,
    DeutPairOutputs.QUINTET_POPULATIONS: 3,
    DeutPairOutputs.TRIPLET_COHERENCES: 4,
    DeutPairOutputs.QUINTET_COHERENCES: 5,
}

# The widths of the five outputs: S is one operator, then 3, 5, 4 and 8.
SLOT_WIDTHS = (None, 3, 5, 4, 8)


def dense(x):
    """A sparse or dense Spinach state as a plain array, for comparison."""
    return np.asarray(x.toarray()) if sps.issparse(x) else np.asarray(x)


@pytest.fixture(scope='module')
def deuteron_pair():
    """A quiet pair of deuteria in Hilbert space, as state_consistency_3 builds."""
    sys = {'magnet': 0, 'isotopes': ['2H', '2H']}
    inter = {'zeeman': {'scalar': [0, 0]}}
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


@pytest.fixture(scope='module')
def everything(deuteron_pair):
    """The top of the ladder, against which every lower level is compared."""
    return deut_pair(deuteron_pair, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES)


def count_dot_calls(monkeypatch, *args, **kwargs) -> int:
    """Run deut_pair and return how many times it evaluated np.dot."""
    real_dot = np.dot
    calls = 0

    def counting_dot(*a, **k):
        nonlocal calls
        calls += 1
        return real_dot(*a, **k)

    monkeypatch.setattr(np, 'dot', counting_dot)
    deut_pair(*args, **kwargs)
    return calls


class TestTheArityIsFiveOnEveryLevel:
    """Fixed arity: the level chooses the computation, never the shape."""

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_five_values_come_back(self, deuteron_pair, level):
        out = deut_pair(deuteron_pair, 0, 1, n_outputs=level)
        assert isinstance(out, tuple)
        assert len(out) == 5

    def test_the_default_call_also_returns_five(self, deuteron_pair):
        assert len(deut_pair(deuteron_pair, 0, 1)) == 5

    def test_the_dephased_call_also_returns_five(self, deuteron_pair):
        assert len(deut_pair(deuteron_pair, 0, 1, {'dephasing': 1})) == 5


class TestUngatedSlotsAreNone:
    """Not [], and not the cell of numeric zeros deut_pair.m leaves behind."""

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_exactly_the_slots_above_the_level_are_none(self, deuteron_pair, level):
        out = deut_pair(deuteron_pair, 0, 1, n_outputs=level)
        filled = FILLED_SLOTS[level]
        assert [x is None for x in out] == [False] * filled + [True] * (5 - filled)

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_a_filled_slot_has_the_width_the_m_file_gives_it(self, deuteron_pair, level):
        out = deut_pair(deuteron_pair, 0, 1, n_outputs=level)
        for slot in range(1, FILLED_SLOTS[level]):
            assert len(out[slot]) == SLOT_WIDTHS[slot]

    def test_the_singlet_is_never_none(self, deuteron_pair):
        """S is ungated in the .m, so even the lowest level computes it."""
        S = deut_pair(deuteron_pair, 0, 1, n_outputs=DeutPairOutputs.SINGLET_POPULATION)[0]
        assert S is not None
        assert dense(S).shape == (9, 9)

    def test_the_default_leaves_the_two_coherence_slots_none(self, deuteron_pair):
        """Seven of the nine call sites in the tree take this path."""
        S, T, Q, Tc, Qc = deut_pair(deuteron_pair, 0, 1)
        assert S is not None and T is not None and Q is not None
        assert Tc is None
        assert Qc is None


class TestAFilledSlotDoesNotDependOnTheLevel:
    """The gate changes whether the work happens, and nothing else."""

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_every_filled_slot_matches_the_top_of_the_ladder(self, deuteron_pair, everything, level):
        out = deut_pair(deuteron_pair, 0, 1, n_outputs=level)
        assert np.array_equal(dense(out[0]), dense(everything[0]))
        for slot in range(1, FILLED_SLOTS[level]):
            for element, (got, want) in enumerate(zip(out[slot], everything[slot])):
                assert np.array_equal(dense(got), dense(want)), f'slot {slot}[{element}] moved at {level.name}'

    def test_the_default_matches_the_top_of_the_ladder_too(self, deuteron_pair, everything):
        S, T, Q, _, _ = deut_pair(deuteron_pair, 0, 1)
        assert np.array_equal(dense(S), dense(everything[0]))
        for got, want in zip(T, everything[1]):
            assert np.array_equal(dense(got), dense(want))
        for got, want in zip(Q, everything[2]):
            assert np.array_equal(dense(got), dense(want))


class TestTheLevelActuallySkipsWork:
    """A gate that computes and discards would pass every test above."""

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_the_trace_coefficient_count_is_the_ladder(self, monkeypatch, deuteron_pair, level):
        calls = count_dot_calls(monkeypatch, deuteron_pair, 0, 1, n_outputs=level)
        assert calls == COEFFICIENTS_PER_ITERATION[level] * ITERATIONS

    def test_the_default_evaluates_nine_of_the_twenty_one_terms(self, monkeypatch, deuteron_pair):
        calls = count_dot_calls(monkeypatch, deuteron_pair, 0, 1)
        assert calls == 9 * ITERATIONS

    def test_the_top_of_the_ladder_evaluates_all_twenty_one(self, monkeypatch, deuteron_pair):
        calls = count_dot_calls(monkeypatch, deuteron_pair, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES)
        assert calls == 21 * ITERATIONS

    def test_declining_the_coherences_is_a_real_saving(self, monkeypatch, deuteron_pair):
        """Twelve of the twenty-one terms per iteration, 972 evaluations."""
        top = count_dot_calls(monkeypatch, deuteron_pair, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES)
        default = count_dot_calls(monkeypatch, deuteron_pair, 0, 1)
        assert top - default == 12 * ITERATIONS


class TestTheDephasingOptionComposesWithTheLevel:
    """dephasing is a nargin gate, which needs no flag, and is independent of the level."""

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_the_counts_scale_by_the_surviving_iterations(self, monkeypatch, deuteron_pair, level):
        calls = count_dot_calls(monkeypatch, deuteron_pair, 0, 1, {'dephasing': 1}, n_outputs=level)
        assert calls == COEFFICIENTS_PER_ITERATION[level] * DEPHASED_ITERATIONS

    def test_dephasing_leaves_the_none_pattern_alone(self, deuteron_pair):
        out = deut_pair(deuteron_pair, 0, 1, {'dephasing': 1})
        assert [x is None for x in out] == [False, False, False, True, True]


class TestTheGrumbleStillFires:
    """`options` is the fourth positional argument, and the grumble's refusals fire."""

    def test_options_is_still_the_fourth_positional_argument(self, deuteron_pair):
        positional = deut_pair(deuteron_pair, 0, 1, {'dephasing': 1})
        keyword = deut_pair(deuteron_pair, 0, 1, options={'dephasing': 1})
        assert np.array_equal(dense(positional[0]), dense(keyword[0]))

    def test_the_same_spin_twice_is_refused(self, deuteron_pair):
        with pytest.raises(ValueError, match='different non-negative integers'):
            deut_pair(deuteron_pair, 0, 0)

    def test_a_spin_index_past_the_end_is_refused(self, deuteron_pair):
        with pytest.raises(ValueError, match='exceeds the number of spins'):
            deut_pair(deuteron_pair, 0, 2)

    def test_a_bad_dephasing_value_is_refused(self, deuteron_pair):
        with pytest.raises(ValueError, match='must be 1 or 0'):
            deut_pair(deuteron_pair, 0, 1, {'dephasing': 2})


class TestTheLevelIsRefusedWhenItIsNotOne:
    """An n_outputs outside the ladder is an error, not a silent clamp.

    Without the check a bare 7 would behave as QUINTET_COHERENCES and a bare 0
    would return the singlet with four Nones, both without a word.
    """

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_every_member_of_the_enum_is_accepted(self, deuteron_pair, level):
        assert len(deut_pair(deuteron_pair, 0, 1, n_outputs=level)) == 5

    @pytest.mark.parametrize('level', [1, 2, 3, 4, 5])
    def test_a_bare_int_on_the_ladder_is_accepted(self, deuteron_pair, level):
        """IntEnum compares by value, so an equal int is the same request."""
        assert len(deut_pair(deuteron_pair, 0, 1, n_outputs=level)) == 5

    @pytest.mark.parametrize('level', [-1, 0, 6, 7, 42])
    def test_a_level_off_the_ladder_is_refused(self, deuteron_pair, level):
        with pytest.raises(ValueError, match='n_outputs must be a DeutPairOutputs level'):
            deut_pair(deuteron_pair, 0, 1, n_outputs=level)

    @pytest.mark.parametrize('level', ['QUINTET_COHERENCES', None, 3.5])
    def test_a_level_that_is_not_a_number_on_the_ladder_is_refused(self, deuteron_pair, level):
        with pytest.raises(ValueError, match='n_outputs must be a DeutPairOutputs level'):
            deut_pair(deuteron_pair, 0, 1, n_outputs=level)

    def test_the_message_names_all_five_levels(self, deuteron_pair):
        with pytest.raises(ValueError) as excinfo:
            deut_pair(deuteron_pair, 0, 1, n_outputs=7)
        for member in DeutPairOutputs:
            assert member.name in str(excinfo.value)

    def test_the_refusal_happens_before_any_work(self, monkeypatch, deuteron_pair):
        """The grumble fires ahead of the double loop, so nothing is computed."""

        def forbidden_dot(*a, **k):
            raise AssertionError('deut_pair evaluated a trace coefficient after a bad level')

        monkeypatch.setattr(np, 'dot', forbidden_dot)
        with pytest.raises(ValueError, match='n_outputs must be a DeutPairOutputs level'):
            deut_pair(deuteron_pair, 0, 1, n_outputs=7)
