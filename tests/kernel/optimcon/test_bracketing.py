"""Parity tests for kernel/optimcon/bracketing.py.

Ground truth is MATLAB R2025b running ``kernel/optimcon/bracketing.m``,
measured against the same two stand-in objectives used below --
the concave quadratic from upstream's
``tests/kernel/test_optimcon_support_paths.m`` and a quartic chosen because
the cubic model is *not* exact for it, so the expansion loop has to run.

Three things here would go unnoticed by a test of anything else:

* on the ``'sectioning'`` exit the function returns the step and the objective
  it was GIVEN, not the ones it just evaluated -- MATLAB leaves ``alpha``,
  ``fx`` and ``gfx`` at their entry values on that path;
* the freeze mask is flattened COLUMN-MAJOR, like the waveform. On a 2x3 mask
  a C-order flatten blanks a different coordinate, and
  ``TestFreezeMask`` distinguishes the two. The mask is applied at three sites
  and the in-loop one needs a trial step short enough to expand, which is what
  ``test_mask_is_reapplied_inside_the_expansion_loop`` supplies;
* the objective-evaluation count is part of the contract, because each
  expansion step costs one gradient evaluation.

The two bracket-capture exits store A and B in OPPOSITE orders, and the second
one is reached only when Armijo and monotonicity both pass, the curvature test
fails and the directional derivative has already turned negative.
``test_reversed_capture_matches_matlab`` is the only thing here that would
notice the two exits being written alike.

Coverage: SCOPE31-PARTIAL -- pins immediate acceptance, both bracket-capture
exits, the expansion loop, all three freeze-mask sites, the divergence refusal
and the grumble. It does not run a real GRAPE
objective; that is the corpus's job.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.bracketing import bracketing
from spintropy.kernel.optimcon.objeval import objeval
from spintropy.kernel.optimcon.output_levels import GrapeOutputs

CONTROL = {
    'freeze': np.array([], dtype=bool),
    'ls_c1': 1e-2,
    'ls_c2': 0.9,
    'ls_tau1': 3,
    'ls_tau2': 0.1,
    'ls_tau3': 0.5,
}


def spin_system(freeze=None) -> dict:
    """Minimal Spinach object carrying the line search settings."""
    control = dict(CONTROL)
    if freeze is not None:
        control['freeze'] = freeze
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


def divergent_objective(
    x, spin_system_arg, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exponential in the first coordinate, so the ascent is unbounded above."""
    with np.errstate(over='ignore'):
        value = np.exp(x[0, 0])
    fidelity = np.array([value])
    grad = None
    if n_outputs > 2:
        grad = np.array([[value], [0.0]])[:, :, None]
    return {'marker': 'divergent'}, fidelity, grad, None


def line_start():
    """Objective, gradient and search direction at the origin."""
    data = workspace((2, 1))
    data, fx_0, gfx_0, _ = objeval(np.zeros(2), line_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT)
    return data, fx_0, gfx_0


class TestImmediateAcceptance:
    """A conservative ascent step passes the Wolfe tests straight away."""

    def test_upstream_fixture(self):
        # tests/kernel/test_optimcon_support_paths.m asserts next_act=='none'
        # and that the accepted step comes back unchanged at 0.1.
        data, fx_0, gfx_0 = line_start()
        a, b, alpha, fx, gfx, next_act, data = bracketing(
            line_objective, 0.1, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert next_act == 'none'
        assert alpha == pytest.approx(0.1, abs=1e-14)
        assert fx > fx_0
        assert gfx.shape == gfx_0.shape

    def test_matches_matlab_numbers(self):
        # MATLAB: fx = -3.2000000000000006, gfx = [1.6000000000000001;
        # -3.2000000000000002], counts fx = 2 and gfx = 2 (one from the
        # objeval that produced fx_0, one from inside bracketing).
        data, fx_0, gfx_0 = line_start()
        _, _, _, fx, gfx, _, data = bracketing(
            line_objective, 0.1, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert fx == pytest.approx(-3.2000000000000006, abs=1e-14)
        assert np.allclose(gfx, [1.6000000000000001, -3.2000000000000002], rtol=0, atol=1e-14)
        assert data['count']['fx'] == 2
        assert data['count']['gfx'] == 2

    def test_bracket_records_are_left_empty(self):
        # MATLAB leaves A and B with empty fields on this path.
        data, fx_0, gfx_0 = line_start()
        a, b, *_ = bracketing(line_objective, 0.1, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system())
        assert a == {'alpha': None, 'fx': None, 'gfx': None}
        assert b == {'alpha': None, 'fx': None, 'gfx': None}


class TestBracketCapture:
    """An overshooting step captures a bracket and defers to sectioning."""

    def test_matches_matlab_records(self):
        # MATLAB: next_act='sectioning', A=(0,-5,[2;-4]), B=(2,-45,[-6;12]).
        data, fx_0, gfx_0 = line_start()
        a, b, alpha, fx, gfx, next_act, data = bracketing(
            line_objective, 2.0, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert next_act == 'sectioning'
        assert a['alpha'] == pytest.approx(0.0, abs=1e-14)
        assert a['fx'] == pytest.approx(-5.0, abs=1e-14)
        assert np.allclose(a['gfx'], [2.0, -4.0], rtol=0, atol=1e-14)
        assert b['alpha'] == pytest.approx(2.0, abs=1e-14)
        assert b['fx'] == pytest.approx(-45.0, abs=1e-14)
        assert np.allclose(b['gfx'], [-6.0, 12.0], rtol=0, atol=1e-14)

    def test_entry_values_are_returned_not_trial_values(self):
        # MATLAB returns alpha=2, fx=-5 and gfx=[2;-4] here -- the arguments it was called
        # with -- and NOT the trial point (-45, [-6;12]) it just evaluated; fmaxnewton()
        # relies on that, discarding these three and taking sectioning's instead
        data, fx_0, gfx_0 = line_start()
        _, _, alpha, fx, gfx, _, _ = bracketing(
            line_objective, 2.0, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert alpha == pytest.approx(2.0, abs=1e-14)
        assert fx == pytest.approx(-5.0, abs=1e-14)
        assert np.allclose(gfx, [2.0, -4.0], rtol=0, atol=1e-14)

    def test_reversed_capture_matches_matlab(self):
        # The SECOND capture exit (see the module docstring) stores the records in the
        # OPPOSITE order to the first -- A is the far endpoint and B the near one
        #
        # MATLAB, concave quadratic started at [0;-2] with dir=[1;0] and
        # alpha=1.95: next_act='sectioning',
        # A=(1.95, -0.90249999999999997, [-1.8999999999999999;0]),
        # B=(0, -1, [2;0]), returns (1.95, -1, [2;0]), one evaluation.
        x_0 = np.array([0.0, -2.0])
        direction = np.array([1.0, 0.0])
        _, fx_0, gfx_0, _ = objeval(
            x_0, line_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        assert fx_0 == pytest.approx(-1.0, abs=1e-14)
        assert np.allclose(gfx_0, [2.0, 0.0], rtol=0, atol=1e-14)
        a, b, alpha, fx, gfx, next_act, data = bracketing(
            line_objective, 1.95, direction, x_0, fx_0, gfx_0, workspace((2, 1)), spin_system()
        )
        assert next_act == 'sectioning'
        # A holds the TRIAL point and B the origin, so alpha descends
        assert a['alpha'] > b['alpha']
        assert a['alpha'] == pytest.approx(1.95, abs=1e-14)
        assert a['fx'] == pytest.approx(-0.90249999999999997, abs=1e-14)
        assert np.allclose(a['gfx'], [-1.8999999999999999, 0.0], rtol=0, atol=1e-14)
        assert b['alpha'] == pytest.approx(0.0, abs=1e-14)
        assert b['fx'] == pytest.approx(-1.0, abs=1e-14)
        assert np.allclose(b['gfx'], [2.0, 0.0], rtol=0, atol=1e-14)
        # The entry values come back on this exit too
        assert alpha == pytest.approx(1.95, abs=1e-14)
        assert fx == pytest.approx(-1.0, abs=1e-14)
        assert np.allclose(gfx, [2.0, 0.0], rtol=0, atol=1e-14)
        assert data['count']['fx'] == 1
        assert data['count']['gfx'] == 1

    def test_quartic_bracket(self):
        # MATLAB on the quartic with a unit step: A=(0,-5,[4;-4]),
        # B=(1,-85,[-108;4]), counts fx=2.
        data = workspace((2, 1))
        data, fx_0, gfx_0, _ = objeval(
            np.zeros(2), quartic_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        assert fx_0 == pytest.approx(-5.0, abs=1e-14)
        assert np.allclose(gfx_0, [4.0, -4.0], rtol=0, atol=1e-14)
        a, b, _, _, _, next_act, data = bracketing(
            quartic_objective, 1.0, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert next_act == 'sectioning'
        assert a['alpha'] == pytest.approx(0.0, abs=1e-14)
        assert b['alpha'] == pytest.approx(1.0, abs=1e-14)
        assert b['fx'] == pytest.approx(-85.0, abs=1e-14)
        assert np.allclose(b['gfx'], [-108.0, 4.0], rtol=0, atol=1e-14)
        assert data['count']['fx'] == 2


class TestExpansionLoop:
    """A step that is too short is grown through cubic_interp."""

    def test_quadratic_expands_twice(self):
        # MATLAB: bracketing(alpha=0.01) accepts at alpha=0.13 with fx=-2.738
        # after four objective evaluations in total (one before the call, three
        # inside). A missing or duplicated objeval moves the count.
        data, fx_0, gfx_0 = line_start()
        _, _, alpha, fx, _, next_act, data = bracketing(
            line_objective, 0.01, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert next_act == 'none'
        assert alpha == pytest.approx(0.13000000000000003, abs=1e-14)
        assert fx == pytest.approx(-2.738, abs=1e-14)
        assert data['count']['fx'] == 4
        assert data['count']['gfx'] == 4

    def test_quartic_expands(self):
        # MATLAB: bracketing(alpha=0.001) on the quartic accepts at alpha=0.040000000000000008,
        # fx=-3.8834713599999993, after four objective evaluations of its own: it was
        # handed a FRESH workspace, so the count is bracketing's alone
        _, fx_0, gfx_0, _ = objeval(
            np.zeros(2), quartic_objective, workspace((2, 1)), spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        _, _, alpha, fx, gfx, next_act, data = bracketing(
            quartic_objective, 0.001, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, workspace((2, 1)), spin_system()
        )
        assert next_act == 'none'
        assert alpha == pytest.approx(0.040000000000000008, abs=1e-14)
        assert fx == pytest.approx(-3.8834713599999993, abs=1e-14)
        assert np.allclose(gfx, [2.3708159999999996, -3.6799999999999997], rtol=0, atol=1e-13)
        assert data['count']['fx'] == 4


class TestFreezeMask:
    """freeze(:) is a COLUMN-MAJOR flatten, and it masks three vectors."""

    target = np.array([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]])

    def waveform_objective(
        self, x, spin_system_arg, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
    ) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
        residual = x - self.target
        fidelity = np.array([-np.sum(residual**2)])
        grad = None
        if n_outputs > 2:
            grad = (-2 * residual)[:, :, None]
        return {}, fidelity, grad, None

    def test_column_major_flatten(self):
        # A 2x3 mask [[1,0,0],[0,1,0]] flattens column-major to [1,0,0,1,0,0], freezing
        # coordinates 0 and 3; a C-order flatten gives [1,0,0,0,1,0] and freezes
        # coordinate 4 instead, and MATLAB's answer is the column-major one
        freeze = np.array([[True, False, False], [False, True, False]])
        assert not np.array_equal((~freeze).ravel(), (~freeze).ravel(order='F'))

        data = workspace((2, 3))
        data, fx_0, gfx_0, _ = objeval(
            np.zeros(6), self.waveform_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        assert fx_0 == pytest.approx(-8.5625, abs=1e-14)
        assert np.allclose(gfx_0, [2.0, 0.5, -4.0, 3.0, 1.0, -2.0], rtol=0, atol=1e-14)

        _, _, alpha, fx, gfx, next_act, data = bracketing(
            self.waveform_objective, 0.05, gfx_0.copy(), np.zeros(6), fx_0, gfx_0, data, spin_system(freeze)
        )
        # MATLAB: next_act='none', fx=-7.5531249999999996,
        # gfx=[0 0.45 -3.6 0 0.9 -1.8]
        assert next_act == 'none'
        assert alpha == pytest.approx(0.05, abs=1e-14)
        assert fx == pytest.approx(-7.5531249999999996, abs=1e-14)
        assert np.allclose(gfx, [0.0, 0.45, -3.6, 0.0, 0.9, -1.8], rtol=0, atol=1e-14)
        assert gfx[3] == 0.0
        assert gfx[4] != 0.0
        assert data['count']['fx'] == 2

    def test_mask_is_reapplied_inside_the_expansion_loop(self):
        # The test above accepts on the first trial point; a step of 0.005 is too short
        # for the curvature test, so the loop expands twice and the gradient returned is
        # the LAST in-loop objeval's, the only one the entry mask cannot reach
        #
        # MATLAB, same 2x3 mask: next_act='none', alpha=0.065000000000000016,
        # fx=-7.2710312500000001, gfx=[0;0.435;-3.48;0;0.87;-1.74], four
        # objective evaluations in total (one before the call, three inside).
        freeze = np.array([[True, False, False], [False, True, False]])
        data = workspace((2, 3))
        data, fx_0, gfx_0, _ = objeval(
            np.zeros(6), self.waveform_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        _, _, alpha, fx, gfx, next_act, data = bracketing(
            self.waveform_objective, 0.005, gfx_0.copy(), np.zeros(6), fx_0, gfx_0, data, spin_system(freeze)
        )
        assert next_act == 'none'
        assert alpha == pytest.approx(0.065000000000000016, abs=1e-14)
        assert fx == pytest.approx(-7.2710312500000001, abs=1e-14)
        assert np.allclose(gfx, [0.0, 0.435, -3.48, 0.0, 0.87, -1.74], rtol=0, atol=1e-14)
        # Dropping the in-loop mask leaves 2 and 3 at the frozen coordinates,
        # because the search direction is zero there and the objective is not
        assert gfx[0] == 0.0
        assert gfx[3] == 0.0
        assert data['count']['fx'] == 4
        assert data['count']['gfx'] == 4

    def test_empty_mask_freezes_nothing(self):
        data, fx_0, gfx_0 = line_start()
        _, _, _, _, gfx, _, _ = bracketing(
            line_objective, 0.1, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system(np.array([], dtype=bool))
        )
        assert np.all(gfx != 0.0)

    def test_callers_direction_is_not_masked_in_place(self):
        # The .m rebinds dir inside the function and MATLAB copies on write;
        # a body that used dir *= keep would blank the caller's array
        freeze = np.array([[True], [False]])
        data, fx_0, gfx_0 = line_start()
        direction = gfx_0.copy()
        bracketing(line_objective, 0.1, direction, np.zeros(2), fx_0, gfx_0, data, spin_system(freeze))
        assert np.array_equal(direction, gfx_0)
        assert direction[0] != 0.0


class TestGrumble:
    """The .m validates the six arguments it can validate cheaply."""

    def test_non_callable_rejected(self):
        data, fx_0, gfx_0 = line_start()
        with pytest.raises(ValueError, match='cost_function must be a callable'):
            bracketing('not a function', 0.1, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system())

    def test_array_alpha_rejected(self):
        data, fx_0, gfx_0 = line_start()
        with pytest.raises(ValueError, match='alpha must be a real scalar'):
            bracketing(line_objective, np.zeros(2), gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system())

    def test_row_vector_direction_rejected(self):
        data, fx_0, gfx_0 = line_start()
        with pytest.raises(ValueError, match='dir must be a real column vector'):
            bracketing(line_objective, 0.1, gfx_0.reshape(1, -1), np.zeros(2), fx_0, gfx_0, data, spin_system())

    def test_mismatched_dimensions_rejected(self):
        data, fx_0, gfx_0 = line_start()
        with pytest.raises(ValueError, match='matching dimensions'):
            bracketing(line_objective, 0.1, gfx_0.copy(), np.zeros(3), fx_0, gfx_0, data, spin_system())

    def test_complex_start_point_rejected(self):
        data, fx_0, gfx_0 = line_start()
        with pytest.raises(ValueError, match='x_0 must be a real column vector'):
            bracketing(line_objective, 0.1, gfx_0.copy(), np.zeros(2, dtype=complex), fx_0, gfx_0, data, spin_system())


class TestDivergence:
    """The expansion stops once it escapes to non-finite values, as the .m's guard does."""

    def test_unbounded_objective_is_refused_by_name(self):
        # Without the guard the expansion runs until the exponential overflows, and the
        # non-finite anchors reach cubic_interp, whose grumble then blames 'f_B'
        data = workspace((2, 1))
        data, fx_0, gfx_0, _ = objeval(
            np.zeros(2), divergent_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        with pytest.raises(ValueError, match='line search expansion diverged'):
            bracketing(divergent_objective, 1.0, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system())

    def test_finite_objective_is_not_refused(self):
        # The same guard must not fire on the well-behaved quartic, whose
        # expansion loop runs and terminates -- otherwise the test above would
        # pass against a guard that refused everything.
        data = workspace((2, 1))
        data, fx_0, gfx_0, _ = objeval(
            np.zeros(2), quartic_objective, data, spin_system(), n_outputs=GrapeOutputs.GRADIENT
        )
        _, _, _, _, _, next_act, _ = bracketing(
            quartic_objective, 0.01, gfx_0.copy(), np.zeros(2), fx_0, gfx_0, data, spin_system()
        )
        assert next_act in ('none', 'sectioning')
