"""The two optimal-control output-level enumerations.

Target: src/spintropy/kernel/optimcon/output_levels.py

These enums give `n_outputs`, the output count MATLAB reads as `nargout`,
named levels in place of a bare `int`. The numbers are fixed so that the
roughly eighty-five threshold comparisons in the optimal-control tree stay
verbatim, which makes the numbers themselves a contract rather than an
implementation detail.

The claims pinned here:

- **the numbers are the fixed ones**, member by member. A test
  that only checked the names would let a renumbering through, and a
  renumbering silently changes what every `if n_outputs > 2:` in the tree means.
- **`IntEnum` semantics hold**, so the existing comparisons work. This is the
  whole reason for `IntEnum` over `Enum` and is asserted directly rather than
  assumed from the base class.
- **the cross-family collision is real and is documented.** `JACOBIAN == 2`
  and `FIDELITY == 2`, so they compare equal. That is a known hazard, not an
  accident, and it is asserted here so that anyone who "fixes" it by
  renumbering breaks a test that explains why they must not.
- **both names reach the flat namespace**, because the output level is part of
  a public calling protocol.
"""

from __future__ import annotations

from enum import IntEnum

import pytest

from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs


class TestTheNumbersAreTheRuling:
    """These values are fixed; they are not free."""

    def test_distortion_levels_are_one_two_three(self):
        assert DistortionOutputs.WAVEFORM == 1
        assert DistortionOutputs.JACOBIAN == 2
        assert DistortionOutputs.HESSIAN == 3

    def test_grape_levels_are_two_three_four(self):
        assert GrapeOutputs.FIDELITY == 2
        assert GrapeOutputs.GRADIENT == 3
        assert GrapeOutputs.HESSIAN == 4

    def test_neither_family_has_a_fourth_member(self):
        """A new member would be a new arity, and the arity is fixed."""
        assert [m.name for m in DistortionOutputs] == ['WAVEFORM', 'JACOBIAN', 'HESSIAN']
        assert [m.name for m in GrapeOutputs] == ['FIDELITY', 'GRADIENT', 'HESSIAN']


class TestIntEnumSemanticsHold:
    """The optimal-control bodies compare against int literals; that must keep working."""

    def test_both_families_are_intenum(self):
        assert issubclass(DistortionOutputs, IntEnum)
        assert issubclass(GrapeOutputs, IntEnum)

    @pytest.mark.parametrize(
        ('level', 'above_two', 'below_two'),
        [
            (DistortionOutputs.WAVEFORM, False, True),
            (DistortionOutputs.JACOBIAN, False, False),
            (DistortionOutputs.HESSIAN, True, False),
        ],
    )
    def test_the_distortion_thresholds_read_as_written(self, level, above_two, below_two):
        """`if n_outputs > 2:` and `if n_outputs < 2:` are the two live forms."""
        assert (level > 2) is above_two
        assert (level < 2) is below_two

    @pytest.mark.parametrize(
        ('level', 'ge_three', 'ge_four'),
        [
            (GrapeOutputs.FIDELITY, False, False),
            (GrapeOutputs.GRADIENT, True, False),
            (GrapeOutputs.HESSIAN, True, True),
        ],
    )
    def test_the_grape_thresholds_read_as_written(self, level, ge_three, ge_four):
        assert (level >= 3) is ge_three
        assert (level >= 4) is ge_four

    def test_equality_against_a_bare_int_holds(self):
        """`if n_outputs == 4:` appears in ensemble.py and objeval.py."""
        assert GrapeOutputs.HESSIAN == 4
        assert DistortionOutputs.JACOBIAN == 2

    def test_a_level_indexes_and_arithmetises_as_its_number(self):
        assert int(GrapeOutputs.GRADIENT) == 3
        assert [0, 1, 2, 3, 4][GrapeOutputs.GRADIENT] == 3


class TestTheCrossFamilyCollisionIsKnown:
    """Asserted so that nobody "fixes" it by renumbering one of the families."""

    def test_jacobian_and_fidelity_compare_equal(self):
        assert DistortionOutputs.JACOBIAN == GrapeOutputs.FIDELITY

    def test_hessian_and_gradient_compare_equal(self):
        assert DistortionOutputs.HESSIAN == GrapeOutputs.GRADIENT

    def test_the_two_hessians_do_not(self):
        """The one place the two families' names agree and their values do not."""
        assert DistortionOutputs.HESSIAN != GrapeOutputs.HESSIAN

    def test_they_are_still_different_types(self):
        """Value equality is not identity: mypy has something to check."""
        assert DistortionOutputs.JACOBIAN is not GrapeOutputs.FIDELITY
        assert type(DistortionOutputs.JACOBIAN) is not type(GrapeOutputs.FIDELITY)


class TestTheFlatNamespaceCarriesThem:
    """The output level is part of a public calling protocol."""

    def test_both_names_import_from_the_top_level_package(self):
        from spintropy import DistortionOutputs as flat_distortion
        from spintropy import GrapeOutputs as flat_grape

        assert flat_distortion is DistortionOutputs
        assert flat_grape is GrapeOutputs
