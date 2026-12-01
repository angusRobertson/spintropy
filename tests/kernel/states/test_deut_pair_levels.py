"""The deuteron-pair output-level enumeration.

Target: src/spintropy/kernel/states/deut_pair_levels.py

`DeutPairOutputs` exists because `deut_pair.m` carries four compute gates and
that makes it the only kernel source in the tree that exceeds the soft budget
of three flags -- and a function that wants four flags is telling you that it
wants a level.

The claims pinned here:

- **the numbers are `deut_pair.m`'s own nargout values.** They are not free:
  each member is the count of outputs MATLAB would have been asked for, and
  `deut_pair`'s four gates are written as inequalities against them.
- **the ladder is monotone and complete.** Five members, 1 through 5, in order,
  with nothing between and nothing beyond. A sixth member would be a rung the
  `.m` does not have.
- **`IntEnum` semantics hold**, because the four gates in `deut_pair.py` are
  `>=` comparisons, and the ordering is the reason for the type.
- **the cross-family value collision is real**, exactly as it is between the
  two optimcon output-level enums. Asserted so that nobody "fixes" it by
  renumbering.
- **the name reaches the flat namespace**, because the level is part of a public
  calling protocol. THIS ONE FAILS until `scripts/gen_exports.py build` is
  re-run, and that is deliberate: it is the same signal `gen_exports.py check`
  gives in the preflight.
"""

from __future__ import annotations

from enum import IntEnum

import pytest

from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs
from spintropy.kernel.states.deut_pair_levels import DeutPairOutputs


class TestTheNumbersAreTheMFilesNargout:
    """deut_pair.m gates at nargout>1, >2, >3 and >4; these are those numbers."""

    def test_the_five_levels_are_one_to_five(self):
        assert DeutPairOutputs.SINGLET_POPULATION == 1
        assert DeutPairOutputs.TRIPLET_POPULATIONS == 2
        assert DeutPairOutputs.QUINTET_POPULATIONS == 3
        assert DeutPairOutputs.TRIPLET_COHERENCES == 4
        assert DeutPairOutputs.QUINTET_COHERENCES == 5

    def test_the_ladder_is_complete_and_in_order(self):
        """A sixth member would be a rung deut_pair.m does not have."""
        assert [m.name for m in DeutPairOutputs] == [
            'SINGLET_POPULATION',
            'TRIPLET_POPULATIONS',
            'QUINTET_POPULATIONS',
            'TRIPLET_COHERENCES',
            'QUINTET_COHERENCES',
        ]
        assert [int(m) for m in DeutPairOutputs] == [1, 2, 3, 4, 5]

    def test_the_default_level_is_the_third_rung(self):
        """7 of the 9 call sites in either tree ask for exactly three outputs."""
        import inspect

        from spintropy.kernel.states.deut_pair import deut_pair

        default = inspect.signature(deut_pair).parameters['n_outputs'].default
        assert default is DeutPairOutputs.QUINTET_POPULATIONS


class TestIntEnumSemanticsHold:
    """deut_pair.py's four gates are `>=` comparisons against these members."""

    def test_the_family_is_intenum(self):
        assert issubclass(DeutPairOutputs, IntEnum)

    @pytest.mark.parametrize(
        ('level', 'wants_triplets', 'wants_quintets', 'wants_tc', 'wants_qc'),
        [
            (DeutPairOutputs.SINGLET_POPULATION, False, False, False, False),
            (DeutPairOutputs.TRIPLET_POPULATIONS, True, False, False, False),
            (DeutPairOutputs.QUINTET_POPULATIONS, True, True, False, False),
            (DeutPairOutputs.TRIPLET_COHERENCES, True, True, True, False),
            (DeutPairOutputs.QUINTET_COHERENCES, True, True, True, True),
        ],
    )
    def test_the_four_gates_read_as_the_m_files_four_nargout_tests(
        self, level, wants_triplets, wants_quintets, wants_tc, wants_qc
    ):
        assert (level >= DeutPairOutputs.TRIPLET_POPULATIONS) is wants_triplets
        assert (level >= DeutPairOutputs.QUINTET_POPULATIONS) is wants_quintets
        assert (level >= DeutPairOutputs.TRIPLET_COHERENCES) is wants_tc
        assert (level >= DeutPairOutputs.QUINTET_COHERENCES) is wants_qc

    @pytest.mark.parametrize('level', list(DeutPairOutputs))
    def test_the_ge_spelling_matches_the_m_files_gt_spelling(self, level):
        """`nargout>N` and `n_outputs >= N+1` agree member for member."""
        assert (level >= DeutPairOutputs.TRIPLET_POPULATIONS) == (level > 1)
        assert (level >= DeutPairOutputs.QUINTET_POPULATIONS) == (level > 2)
        assert (level >= DeutPairOutputs.TRIPLET_COHERENCES) == (level > 3)
        assert (level >= DeutPairOutputs.QUINTET_COHERENCES) == (level > 4)

    def test_a_level_arithmetises_as_its_number(self):
        assert int(DeutPairOutputs.TRIPLET_COHERENCES) == 4
        assert DeutPairOutputs.QUINTET_COHERENCES - DeutPairOutputs.SINGLET_POPULATION == 4


class TestTheCrossFamilyCollisionIsKnown:
    """IntEnum compares by value across enum classes; only mypy separates them."""

    def test_the_three_families_collide_at_three(self):
        assert DeutPairOutputs.QUINTET_POPULATIONS == DistortionOutputs.HESSIAN
        assert DeutPairOutputs.QUINTET_POPULATIONS == GrapeOutputs.GRADIENT

    def test_they_are_still_different_types(self):
        assert type(DeutPairOutputs.QUINTET_POPULATIONS) is not type(DistortionOutputs.HESSIAN)
        assert DeutPairOutputs.QUINTET_POPULATIONS is not GrapeOutputs.GRADIENT

    def test_this_family_reaches_higher_than_either_other(self):
        """Five rungs against three; nothing in optimcon means level 5."""
        assert max(DeutPairOutputs) == 5
        assert max(DistortionOutputs) == 3
        assert max(GrapeOutputs) == 4


class TestTheFlatNamespaceCarriesIt:
    """The output level is part of a public calling protocol."""

    def test_the_name_imports_from_the_top_level_package(self):
        """Fails until `scripts/gen_exports.py build` is re-run -- by design."""
        from spintropy import DeutPairOutputs as flat

        assert flat is DeutPairOutputs
