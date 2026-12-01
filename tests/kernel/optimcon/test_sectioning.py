"""Parity tests for kernel/optimcon/sectioning.py.

Ground truth is MATLAB R2025b running ``kernel/optimcon/sectioning.m``
against the same stand-in objectives as ``test_bracketing.py``.

The three things this file exists to pin:

* the collapse threshold is MATLAB's ``eps(max(1,|a.fx|))`` -- the spacing to
  the next float above that value -- and NOT the ``eps*max(1,|fx_0|)``
  product. ``TestCollapseThreshold`` builds a
  bracket whose displacement lands strictly between the two, and MATLAB was
  run on that same bracket to confirm which way it goes.
* the bracket records are MATLAB STRUCTS, passed by value. A literal
  transliteration of ``a.alpha=alpha`` to ``a['alpha']=alpha`` would rewrite
  the caller's dictionaries; ``TestValueSemantics`` fails if it does.
* the ``b=tmp`` swap and the lower-endpoint advance it guards. Reaching them
  needs a trial step that passes Armijo and monotonicity and then FAILS the
  curvature test, which ``ls_c2=0.9`` makes hard to arrange -- the wide-bracket
  case does not manage it, and ``TestSwapAndSecondCollapseExit`` does, with
  ``ls_c2=1e-14``.

Coverage: SCOPE31-PARTIAL -- pins the successful exit, both -2 exits, the
value semantics, the swap branch and the grumble. It does not run a real GRAPE
objective; that is the corpus's job.

One thing here is deliberately NOT pinned: deleting the second ``-2`` return
outright changes no output, because the first threshold test catches the same
collapsed bracket one ``cubic_interp`` later and returns the identical tuple.
The values that exit hands back ARE pinned.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.objeval import objeval
from spintropy.kernel.optimcon.output_levels import GrapeOutputs
from spintropy.kernel.optimcon.sectioning import sectioning

CONTROL = {
    'freeze': np.array([], dtype=bool),
    'ls_c1': 1e-2,
    'ls_c2': 0.9,
    'ls_tau1': 3,
    'ls_tau2': 0.1,
    'ls_tau3': 0.5,
}


class ObjectiveWasEvaluated(Exception):
    """Raised by the sentinel objective so a call can be detected without looping."""


def spin_system(freeze=None, ls_c2=None) -> dict:
    """Minimal Spinach object carrying the line search settings."""
    control = dict(CONTROL)
    if freeze is not None:
        control['freeze'] = freeze
    if ls_c2 is not None:
        control['ls_c2'] = ls_c2
    return {'sys': {'output': 'hush'}, 'control': control}


def workspace(x_shape) -> dict:
    """The optimisation workspace fields objeval() reads and writes."""
    return {'x_shape': x_shape, 'count': {'fx': 0, 'gfx': 0, 'hfx': 0, 'rfo': 0}}


def line_objective(
    x, spin_system_arg, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Concave quadratic peaking at [1, -2], as in upstream's test."""
    target = np.array([[1.0], [-2.0]])
    residual = x - target
    fidelity = np.array([-np.sum(residual**2)])
    grad = None
    if n_outputs > 2:
        grad = (-2 * residual)[:, :, None]
    return {'marker': 'line'}, fidelity, grad, None


def quartic_objective(
    x, spin_system_arg, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Quartic in the first coordinate, so the cubic model is inexact."""
    fidelity = np.array([-((x[0, 0] - 1) ** 4) - (x[1, 0] + 2) ** 2])
    grad = None
    if n_outputs > 2:
        grad = np.array([[-4 * (x[0, 0] - 1) ** 3], [-2 * (x[1, 0] + 2)]])[:, :, None]
    return {'marker': 'quartic'}, fidelity, grad, None


def sentinel_objective(
    x, spin_system_arg, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Announce that the objective was reached, without running a search."""
    raise ObjectiveWasEvaluated


def start(objective):
    """Objective value and gradient at the origin."""
    _, fx_0, gfx_0, _ = objeval(
        np.zeros(2), objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
    )
    return fx_0, gfx_0


class TestSuccessfulExit:
    """The quadratic's maximum lies inside the seeded bracket."""

    def test_upstream_fixture(self):
        # tests/kernel/test_optimcon_support_paths.m asserts alpha=0.5, fx=0,
        # a vanishing gradient and exitflag 0.
        fx_0, gfx_0 = start(line_objective)
        direction = gfx_0.copy()
        _, b_fx, b_gfx, _ = objeval(
            direction, line_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 1.0, 'fx': b_fx, 'gfx': b_gfx}
        alpha, fx_1, gfx_1, exitflag, data = sectioning(
            line_objective, bracket_a, bracket_b, np.zeros(2), fx_0, gfx_0, direction, workspace((2, 1)), spin_system()
        )
        assert exitflag == 0
        assert alpha == pytest.approx(0.5, abs=1e-12)
        assert fx_1 == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(gfx_1, np.zeros(2), rtol=0, atol=1e-12)
        # MATLAB spends exactly one objective evaluation here
        assert data['count']['fx'] == 1
        assert data['count']['gfx'] == 1

    def test_quartic_needs_three_evaluations(self):
        # MATLAB, on the bracket bracketing() produced for the quartic at
        # alpha=1: alpha=0.46466947282604315, fx=-0.56362410658279027,
        # gfx=[-2.5325080507236448; -0.2826442173916548], exitflag 0. The .m
        # was handed the workspace bracketing left behind, whose count was 2,
        # and reported 3, so sectioning spent exactly one evaluation.
        fx_0, gfx_0 = start(quartic_objective)
        direction = gfx_0.copy()
        _, b_fx, b_gfx, _ = objeval(
            direction, quartic_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 1.0, 'fx': b_fx, 'gfx': b_gfx}
        alpha, fx_1, gfx_1, exitflag, data = sectioning(
            quartic_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            fx_0,
            gfx_0,
            direction,
            workspace((2, 1)),
            spin_system(),
        )
        assert exitflag == 0
        assert alpha == pytest.approx(0.46466947282604315, abs=1e-13)
        assert fx_1 == pytest.approx(-0.56362410658279027, abs=1e-13)
        assert np.allclose(gfx_1, [-2.5325080507236448, -0.2826442173916548], rtol=0, atol=1e-12)
        assert data['count']['fx'] == 1


class TestWideBracket:
    """A bracket wide enough to overshoot takes three iterations to contract."""

    def test_matches_matlab(self):
        # MATLAB, seeded with A=(0,-5) and B=(4,-50821) on the quartic and a
        # FRESH workspace: alpha=0.31604683628450969,
        # fx=-0.54629159856549603, gfx=[-0.073755773698290866;
        # -1.4716253097239225], exitflag 0, three objective evaluations. Two of
        # those three are loop iterations, so the upper-endpoint move has to be
        # right for the number to come out.
        #
        # It does NOT reach the swap: every iteration here fails Armijo or
        # monotonicity and moves b, and the last one is accepted on curvature.
        # TestSwapAndSecondCollapseExit is what drives the other side of that ladder.
        fx_0, gfx_0 = start(quartic_objective)
        direction = gfx_0.copy()
        _, b_fx, b_gfx, _ = objeval(
            4.0 * direction, quartic_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        assert b_fx == pytest.approx(-50821.0, abs=1e-8)
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 4.0, 'fx': b_fx, 'gfx': b_gfx}
        alpha, fx_1, gfx_1, exitflag, data = sectioning(
            quartic_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            fx_0,
            gfx_0,
            direction,
            workspace((2, 1)),
            spin_system(),
        )
        assert exitflag == 0
        assert alpha == pytest.approx(0.31604683628450969, abs=1e-13)
        assert fx_1 == pytest.approx(-0.54629159856549603, abs=1e-13)
        assert np.allclose(gfx_1, [-0.073755773698290866, -1.4716253097239225], rtol=0, atol=1e-12)
        assert data['count']['fx'] == 3


class TestSwapAndSecondCollapseExit:
    """The lower-endpoint advance, the b=tmp swap, and the SECOND -2 return."""

    # MATLAB R2025b: quartic started at [0;-2] with dir=[1;0] and
    # ls_c2=1e-14, seeded with A=(0,f(0),g(0)) and B=(b,f(b),g(b)). The
    # curvature tolerance is tight enough that no trial step is ever accepted,
    # so the search walks the lower endpoint up to the quartic's maximum and
    # exits when the bracket stops resolving. An instrumented copy of the .m
    # confirmed the route: 'move a' then 'b=tmp' twice, then the SECOND -2
    # return -- the one after the bracket update, not the one before objeval.
    # fmt: off
    MATLAB_CASES = [
        # b      alpha                  fx_1                       gfx_1                       count
        (1.98,   0.99997662315484237,  -2.9863699078361468e-19,     5.1099622514485083e-14,     10),
        (4.0,    1.0000424295756263,   -3.2409680684748369e-18,    -3.0553857969463147e-13,     11),
    ]
    # fmt: on

    @pytest.mark.parametrize(('upper', 'alpha_ref', 'fx_ref', 'gfx_ref', 'count_ref'), MATLAB_CASES)
    def test_matches_matlab(self, upper, alpha_ref, fx_ref, gfx_ref, count_ref):
        settings = spin_system(ls_c2=1e-14)
        x_0 = np.array([0.0, -2.0])
        direction = np.array([1.0, 0.0])
        _, fx_0, gfx_0, _ = objeval(
            x_0, quartic_objective, workspace((2, 1)), settings, n_outputs=GrapeOutputs.GRADIENT
        )
        assert fx_0 == pytest.approx(-1.0, abs=1e-14)
        assert np.allclose(gfx_0, [4.0, 0.0], rtol=0, atol=1e-14)
        _, b_fx, b_gfx, _ = objeval(
            x_0 + upper * direction, quartic_objective, workspace((2, 1)), settings, n_outputs=GrapeOutputs.GRADIENT
        )
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': upper, 'fx': b_fx, 'gfx': b_gfx}
        alpha, fx_1, gfx_1, exitflag, data = sectioning(
            quartic_objective,
            bracket_a,
            bracket_b,
            x_0,
            fx_0,
            gfx_0,
            direction,
            workspace((2, 1)),
            settings,
        )
        assert exitflag == -2
        # the lower endpoint has walked all the way to the quartic's maximum,
        # which it can only do through the a-advance and the swap that follows
        assert alpha == pytest.approx(alpha_ref, rel=0, abs=1e-15)
        assert fx_1 == pytest.approx(fx_ref, rel=1e-12, abs=0)
        assert np.allclose(gfx_1, [gfx_ref, 0.0], rtol=1e-12, atol=0)
        assert data['count']['fx'] == count_ref
        assert data['count']['gfx'] == count_ref


class TestValueSemantics:
    """MATLAB structs are copied on assignment; Python dictionaries are not."""

    def test_caller_brackets_are_untouched(self):
        fx_0, gfx_0 = start(quartic_objective)
        direction = gfx_0.copy()
        _, b_fx, b_gfx, _ = objeval(
            4.0 * direction, quartic_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 4.0, 'fx': b_fx, 'gfx': b_gfx}
        before_a = dict(bracket_a)
        before_b = dict(bracket_b)
        sectioning(
            quartic_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            fx_0,
            gfx_0,
            direction,
            workspace((2, 1)),
            spin_system(),
        )
        # MATLAB leaves the caller's A at alpha=0 and B at alpha=4; a body that
        # wrote a['alpha']=alpha in place would have moved both by now.
        assert bracket_a['alpha'] == before_a['alpha']
        assert bracket_a['fx'] == before_a['fx']
        assert bracket_b['alpha'] == before_b['alpha']
        assert bracket_b['fx'] == before_b['fx']
        assert np.array_equal(bracket_a['gfx'], before_a['gfx'])
        assert np.array_equal(bracket_b['gfx'], before_b['gfx'])

    def test_callers_direction_is_not_masked_in_place(self):
        freeze = np.array([[True], [False]])
        fx_0, gfx_0 = start(line_objective)
        direction = gfx_0.copy()
        _, b_fx, b_gfx, _ = objeval(
            direction, line_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 1.0, 'fx': b_fx, 'gfx': b_gfx}
        alpha, fx_1, gfx_1, exitflag, data = sectioning(
            line_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            fx_0,
            gfx_0,
            direction,
            workspace((2, 1)),
            spin_system(freeze),
        )
        assert np.array_equal(direction, gfx_0)
        assert direction[0] != 0.0
        # MATLAB, same call with freeze=logical([1;0]): alpha=0.5, fx=-1,
        # gfx=[0;0], exitflag 0, one objective evaluation. Freezing the first
        # coordinate leaves the objective one unit short of its maximum.
        assert exitflag == 0
        assert alpha == pytest.approx(0.5, abs=1e-12)
        assert fx_1 == pytest.approx(-1.0, abs=1e-12)
        assert np.allclose(gfx_1, np.zeros(2), rtol=0, atol=1e-12)
        assert data['count']['fx'] == 1


class TestCollapseThreshold:
    """eps(max(1,|a.fx|)) -- the float spacing, not eps times the value."""

    @staticmethod
    def _run(dir_deriv):
        # A bracket whose cubic model peaks exactly at end_b = 0.5, so the
        # trial step is alpha=0.5 and the displacement product is 0.5*dir_deriv.
        bracket_a = {'alpha': 0.0, 'fx': -5.0, 'gfx': np.array([dir_deriv, 0.0])}
        bracket_b = {'alpha': 1.0, 'fx': -4.0, 'gfx': np.array([dir_deriv, 0.0])}
        return sectioning(
            sentinel_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            -5.0,
            np.array([dir_deriv, 0.0]),
            np.array([1.0, 0.0]),
            workspace((2, 1)),
            spin_system(),
        )

    def test_the_two_candidate_thresholds_really_differ(self):
        # eps(5) = 8.881784197001252e-16 (MATLAB, measured) against
        # eps*5 = 1.1102230246251565e-15. The probe below sits between them.
        assert np.spacing(5.0) == pytest.approx(8.881784197001252e-16, rel=0, abs=0)
        assert np.finfo(float).eps * 5 == pytest.approx(1.1102230246251565e-15, rel=0, abs=0)
        assert np.spacing(5.0) < 1e-15 < np.finfo(float).eps * 5

    def test_displacement_above_the_spacing_is_pursued(self):
        # Product = 0.5*2e-15 = 1e-15, which is ABOVE eps(5) and BELOW eps*5.
        # MATLAB reaches the objective here -- measured with the same sentinel.
        # The eps*max(1,|fx|) form would return -2 instead.
        with pytest.raises(ObjectiveWasEvaluated):
            self._run(2e-15)

    def test_displacement_below_the_spacing_gives_minus_two(self):
        # Product = 5e-16, below eps(5). MATLAB: alpha=0, fx=-5,
        # gfx=[1e-15;0], exitflag -2 -- the LOWER bracket record, returned
        # untouched, not the trial point.
        alpha, fx_1, gfx_1, exitflag, data = self._run(1e-15)
        assert exitflag == -2
        assert alpha == 0.0
        assert fx_1 == -5.0
        assert np.allclose(gfx_1, [1e-15, 0.0], rtol=0, atol=1e-30)
        assert data['count']['fx'] == 0

    def test_collapsed_bracket_returns_the_lower_endpoint(self):
        # MATLAB, with A=(0.5,0,[0;0]) and B=(0.5000000001,0,[0;0]):
        # alpha=0.5, fx=0, gfx=[0;0], exitflag -2.
        fx_0, gfx_0 = start(line_objective)
        bracket_a = {'alpha': 0.5, 'fx': 0.0, 'gfx': np.zeros(2)}
        bracket_b = {'alpha': 0.5000000001, 'fx': 0.0, 'gfx': np.zeros(2)}
        alpha, fx_1, gfx_1, exitflag, _ = sectioning(
            line_objective,
            bracket_a,
            bracket_b,
            np.zeros(2),
            fx_0,
            gfx_0,
            gfx_0.copy(),
            workspace((2, 1)),
            spin_system(),
        )
        assert exitflag == -2
        assert alpha == pytest.approx(0.5, abs=1e-14)
        assert fx_1 == pytest.approx(0.0, abs=1e-14)
        assert np.array_equal(gfx_1, np.zeros(2))


class TestGrumble:
    """The .m validates both bracket records field by field."""

    def brackets(self):
        fx_0, gfx_0 = start(line_objective)
        bracket_a = {'alpha': 0.0, 'fx': fx_0, 'gfx': gfx_0}
        bracket_b = {'alpha': 1.0, 'fx': -5.0, 'gfx': np.array([-2.0, 4.0])}
        return fx_0, gfx_0, bracket_a, bracket_b

    def call(self, **overrides):
        fx_0, gfx_0, bracket_a, bracket_b = self.brackets()
        kwargs = {
            'cost_function': line_objective,
            'a': bracket_a,
            'b': bracket_b,
            'x_0': np.zeros(2),
            'fx_0': fx_0,
            'gfx_0': gfx_0,
            'direction': gfx_0.copy(),
            'data': workspace((2, 1)),
            'spin_system': spin_system(),
        }
        kwargs.update(overrides)
        return sectioning(**kwargs)

    def test_non_callable_rejected(self):
        with pytest.raises(ValueError, match='cost_function must be a callable'):
            self.call(cost_function='not a function')

    def test_non_dict_bracket_rejected(self):
        with pytest.raises(ValueError, match='A must be a structure'):
            self.call(a=[0.0, -5.0])

    def test_missing_field_rejected(self):
        with pytest.raises(ValueError, match='B must contain alpha, fx, and gfx fields'):
            self.call(b={'alpha': 1.0, 'fx': -5.0})

    def test_array_bracket_step_rejected(self):
        _, _, _, bracket_b = self.brackets()
        with pytest.raises(ValueError, match='B.alpha must be a real scalar'):
            self.call(b={**bracket_b, 'alpha': np.zeros(2)})

    def test_row_vector_bracket_gradient_rejected(self):
        _, _, bracket_a, _ = self.brackets()
        with pytest.raises(ValueError, match='A.gfx must be a real column vector'):
            self.call(a={**bracket_a, 'gfx': bracket_a['gfx'].reshape(1, -1)})

    def test_mismatched_dimensions_rejected(self):
        with pytest.raises(ValueError, match='all vectors must have matching dimensions'):
            self.call(x_0=np.zeros(3))
