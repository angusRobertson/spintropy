"""Parity tests for kernel/optimcon/alpha_conds.py.

Ground truth is MATLAB R2025b running ``kernel/optimcon/alpha_conds.m`` on the
same inputs, with the fixture Spinach's own
``tests/kernel/test_optimcon_support_paths.m`` uses: ``dir=[2;-4]``,
``gfx_0=dir``, ``gfx_1=[1.6;-3.2]`` and the ``optimcon.m`` defaults
``ls_c1=1e-2``, ``ls_c2=0.9``.

The three inequalities are the whole content of the function and each one is
pinned at its boundary, because the boundary is where a mis-transcribed ``>``
for ``>=`` is the only visible difference. Every boundary value below was read
off MATLAB, not derived here.

Coverage: SCOPE31-PARTIAL -- pins all four test types, their boundaries, the
constant each one reads, and the grumble. It does not exercise
alpha_conds() inside a line search; that is
tests/kernel/optimcon/test_bracketing.py and test_sectioning.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.alpha_conds import alpha_conds

# The line search settings optimcon() installs by default
CONTROL = {
    'freeze': np.array([], dtype=bool),
    'ls_c1': 1e-2,
    'ls_c2': 0.9,
    'ls_tau1': 3,
    'ls_tau2': 0.1,
    'ls_tau3': 0.5,
}


def spin_system() -> dict:
    """Minimal Spinach object carrying the line search settings."""
    return {'sys': {'output': 'hush'}, 'control': dict(CONTROL)}


class TestMonotonicIncrease:
    """Test type 0 is a strict increase in the objective."""

    def test_larger_objective_accepted(self):
        # MATLAB: alpha_conds(0,[],1,2,[],[],[],ss) == 1
        assert alpha_conds(0, None, 1, 2, None, None, None, spin_system()) is True

    def test_smaller_objective_rejected(self):
        # MATLAB: alpha_conds(0,[],2,1,[],[],[],ss) == 0
        assert alpha_conds(0, None, 2, 1, None, None, None, spin_system()) is False

    def test_equal_objective_rejected(self):
        # The comparison is strict: MATLAB returns 0 for fx_1 == fx_0, and a
        # body written with >= would return True here
        assert alpha_conds(0, None, 1, 1, None, None, None, spin_system()) is False


class TestArmijo:
    """Test type 1 is the sufficient-increase condition, and it is not strict."""

    direction = np.array([2.0, -4.0])
    gfx_0 = np.array([2.0, -4.0])

    def test_upstream_fixture(self):
        # MATLAB: alpha_conds(1,0.1,-5,-3.2,gfx_0,[],dir,ss) == 1
        assert alpha_conds(1, 0.1, -5, -3.2, self.gfx_0, None, self.direction, spin_system()) is True

    def test_boundary_is_inclusive(self):
        # MATLAB reports the right-hand side as exactly -4.9800000000000004 and
        # accepts it, because the .m writes >=; a body using > fails here
        rhs = -5 + 1e-2 * 0.1 * (self.gfx_0 @ self.direction)
        assert rhs == pytest.approx(-4.98, abs=1e-15)
        assert alpha_conds(1, 0.1, -5, rhs, self.gfx_0, None, self.direction, spin_system()) is True

    def test_just_below_boundary_rejected(self):
        rhs = -5 + 1e-2 * 0.1 * (self.gfx_0 @ self.direction)
        assert alpha_conds(1, 0.1, -5, rhs - 1e-12, self.gfx_0, None, self.direction, spin_system()) is False

    def test_reads_ls_c1_and_not_ls_c2(self):
        # Swapping the two constants is the likeliest silent mistake. With
        # ls_c2=0.9 in place of ls_c1 the threshold becomes -5+0.09*20 = -3.2,
        # so a trial value of -4.0 flips from accepted to rejected.
        assert alpha_conds(1, 0.1, -5, -4.0, self.gfx_0, None, self.direction, spin_system()) is True
        swapped = spin_system()
        swapped['control']['ls_c1'] = 0.9
        assert alpha_conds(1, 0.1, -5, -4.0, self.gfx_0, None, self.direction, swapped) is False

    def test_inner_product_is_contracted(self):
        # gfx_0 @ dir is 4+16 = 20 for the fixture. An element-wise product
        # would leave a two-element array and bool() would raise.
        assert self.gfx_0 @ self.direction == pytest.approx(20.0)


class TestStrongWolfeCurvature:
    """Test type 2 compares |g1.d| against ls_c2 |g0.d|, inclusively."""

    direction = np.array([2.0, -4.0])
    gfx_0 = np.array([2.0, -4.0])
    gfx_1 = np.array([1.6, -3.2])

    def test_upstream_fixture(self):
        # MATLAB: alpha_conds(2,[],[],[],gfx_0,gfx_1,dir,ss) == 1
        assert alpha_conds(2, None, None, None, self.gfx_0, self.gfx_1, self.direction, spin_system()) is True

    def test_boundary_is_inclusive(self):
        # |0.9*g0.d| == 0.9*|g0.d| exactly; MATLAB accepts it because the .m
        # writes <=, and a body using < fails here
        assert alpha_conds(2, None, None, None, self.gfx_0, 0.9 * self.gfx_0, self.direction, spin_system()) is True

    def test_larger_curvature_rejected(self):
        assert alpha_conds(2, None, None, None, self.gfx_0, 0.95 * self.gfx_0, self.direction, spin_system()) is False

    def test_absolute_values_on_both_sides(self):
        # A sign-flipped trial gradient has the same magnitude and must still
        # pass; dropping either abs() would reject it.
        assert alpha_conds(2, None, None, None, self.gfx_0, -self.gfx_1, self.direction, spin_system()) is True
        assert alpha_conds(2, None, None, None, -self.gfx_0, self.gfx_1, self.direction, spin_system()) is True


class TestAscentDirection:
    """Test type 3 asks whether the directional derivative is still positive."""

    direction = np.array([2.0, -4.0])
    gfx_1 = np.array([1.6, -3.2])

    def test_positive_slope_accepted(self):
        # MATLAB: alpha_conds(3,[],[],[],[],gfx_1,dir,ss) == 1
        assert alpha_conds(3, None, None, None, None, self.gfx_1, self.direction, spin_system()) is True

    def test_negative_slope_rejected(self):
        # MATLAB: alpha_conds(3,[],[],[],[],-gfx_1,dir,ss) == 0
        assert alpha_conds(3, None, None, None, None, -self.gfx_1, self.direction, spin_system()) is False

    def test_zero_slope_rejected(self):
        orthogonal = np.array([2.0, 1.0])
        assert orthogonal @ self.direction == pytest.approx(0.0)
        assert alpha_conds(3, None, None, None, None, orthogonal, self.direction, spin_system()) is False


class TestGrumble:
    """The .m validates only the arguments the selected test actually reads."""

    direction = np.array([2.0, -4.0])
    gfx_0 = np.array([2.0, -4.0])

    def test_unknown_test_type_rejected(self):
        # MATLAB: alpha_conds(4,...) errors with this message
        with pytest.raises(ValueError, match='test_type must be 0, 1, 2, or 3'):
            alpha_conds(4, None, 1, 2, None, None, None, spin_system())

    def test_logical_test_type_rejected(self):
        # isnumeric(true) is FALSE in MATLAB, and it errors -- measured. Python
        # makes this non-obvious because bool is a subclass of int.
        with pytest.raises(ValueError, match='test_type must be 0, 1, 2, or 3'):
            alpha_conds(True, None, 1, 2, None, None, None, spin_system())

    def test_float_valued_test_type_accepted(self):
        # ismember(2.0,[0 1 2 3]) is a VALUE check, so MATLAB accepts
        # alpha_conds(2.0,...) and returns 1 on the upstream fixture; an
        # isinstance(x, int) check would reject a value MATLAB takes
        gfx_1 = np.array([1.6, -3.2])
        assert alpha_conds(2.0, None, None, None, self.gfx_0, gfx_1, self.direction, spin_system()) is True

    def test_row_vector_gradient_rejected(self):
        # MATLAB iscolumn() rejects a 1-by-n gradient; the 1-D convention here
        # rejects anything that is not 1-D.
        with pytest.raises(ValueError, match='gfx_0 must be a real column vector'):
            alpha_conds(1, 0.1, -5, -3.2, self.gfx_0.reshape(1, -1), None, self.direction, spin_system())

    def test_mismatched_dimensions_rejected(self):
        with pytest.raises(ValueError, match='matching dimensions'):
            alpha_conds(1, 0.1, -5, -3.2, np.array([1.0, 2.0, 3.0]), None, self.direction, spin_system())

    def test_missing_objective_rejected_for_type_zero(self):
        with pytest.raises(ValueError, match='fx_1 must be a real scalar'):
            alpha_conds(0, None, 1, None, None, None, None, spin_system())

    def test_missing_alpha_rejected_for_type_one(self):
        with pytest.raises(ValueError, match='alpha must be a real scalar'):
            alpha_conds(1, None, -5, -3.2, self.gfx_0, None, self.direction, spin_system())

    def test_unused_arguments_are_not_validated(self):
        # Type 0 reads neither the gradients nor the direction, and bracketing()
        # calls it with None in all five of those slots, so validating them
        # would break the only caller
        assert alpha_conds(0, None, 1, 2, None, None, None, spin_system()) is True

    def test_complex_gradient_rejected(self):
        with pytest.raises(ValueError, match='gfx_0 must be a real column vector'):
            alpha_conds(1, 0.1, -5, -3.2, self.gfx_0.astype(complex), None, self.direction, spin_system())

    def test_empty_gradient_rejected(self):
        with pytest.raises(ValueError, match='gfx_0 must be a real column vector'):
            alpha_conds(1, 0.1, -5, -3.2, np.array([]), None, np.array([]), spin_system())
