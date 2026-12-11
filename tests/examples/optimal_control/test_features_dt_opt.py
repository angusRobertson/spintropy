"""Tests for examples/optimal_control/features_dt_opt.py.

features_dt_opt.m optimises the six slice durations of a composite inversion
pulse with

    options=optimoptions('fmincon','SpecifyObjectiveGradient',true,...
                         'Display','iter','HessianApproximation','lbfgs');
    lb=zeros(size(dt_old)); Aeq=ones(size(dt_old))'; beq=sum(dt_old);
    dt_new=fmincon(target_fun,dt_old,[],[],Aeq,beq,lb,[],[],options);

No algorithm is named, so fmincon runs its default, interior-point, with the
defaults that MATLAB R2025b's fmincon documentation gives for it:
MaxIterations 1000, OptimalityTolerance and ConstraintTolerance 1e-6,
StepTolerance 1e-10, InitTrustRegionRadius sqrt(numberOfVariables),
InitBarrierParam 0.1, and the bounds honoured at every iterate. SciPy's
counterpart is ``minimize(method='trust-constr')``, which takes its
interior-point path when bounds are given, here with the analytic gradient, a
quasi-Newton (BFGS) Hessian and the same caps.

The example is run with its ``minimize`` replaced by a recorder. The recorder
hands the example's own objective and arguments to the real ``minimize``,
keeps what it receives and returns, and then stops the example, before the
spectra, which do not feed back into the optimisation.

Coverage: SCOPE31-PARTIAL -- the duration optimisation only. The spectra are
covered only by the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import BFGS, Bounds, LinearConstraint, minimize

from spintropy.examples.optimal_control import features_dt_opt as module

#: The six slice durations of the initial guess, microseconds.
DT_OLD = 10.0 * np.array([3.0, 4.0, 1.0, 3.0, 4.0, 1.0])

#: fmincon's dt_new for features_dt_opt.m, from MATLAB R2025b.
MATLAB_DT_NEW = np.array(
    [31.096863720201604, 41.64712058032401, 8.143348244939302, 28.24843394423308, 40.15257298214899, 10.711660528153018]
)

#: The largest difference from MATLAB's dt_new allowed, relative to the larger duration. The
#: example's answer lies 2.2e-6 away, and SLSQP, which stops on its own convergence test, ends
#: 3.7e-4 away. A 1e-6 test on the gradient leaves an answer up to about 3.5e-5 from the exact
#: optimum here, since the smallest curvature along the constraint is 1.7e-3 per square
#: microsecond, and this bound sits above that and seven times below SLSQP's answer.
AGREEMENT_WITH_MATLAB = 5e-5


class _StopAfterTheOptimiser(Exception):
    """Raised by the recorder, so that the example ends once dt_new is known."""


@pytest.fixture(scope='module')
def optimiser_call():
    """Run features_dt_opt() up to its optimiser; return what minimize received and returned."""
    seen: dict = {}

    def recording_minimize(fun, x0, **kwargs):
        evaluated = []

        # Record every point the objective is asked about
        def counted_fun(x):
            evaluated.append(np.array(x, dtype=float))
            return fun(x)

        # Run the real optimiser on the example's own arguments, then stop the example
        seen['fun'] = fun
        seen['x0'] = np.array(x0, dtype=float)
        seen['kwargs'] = kwargs
        seen['result'] = minimize(counted_fun, x0, **kwargs)
        seen['evaluated'] = evaluated
        raise _StopAfterTheOptimiser

    # Run the example with the recorder in place of its minimize
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'minimize', recording_minimize)
    try:
        with pytest.raises(_StopAfterTheOptimiser):
            module.features_dt_opt()
    finally:
        patch.undo()
    return seen


def test_the_initial_guess_is_the_examples(optimiser_call):
    """dt_old=10*[3; 4; 1; 3; 4; 1], so the six durations total 160 microseconds."""
    np.testing.assert_array_equal(optimiser_call['x0'], DT_OLD)


def test_the_optimiser_is_scipys_interior_point_method(optimiser_call):
    """fmincon's default algorithm is interior-point; trust-constr takes that path when bounds are given."""
    assert optimiser_call['kwargs']['method'] == 'trust-constr'
    assert optimiser_call['result'].method == 'tr_interior_point'


def test_the_caps_and_tolerances_are_fmincons_interior_point_defaults(optimiser_call):
    """MaxIterations, the two 1e-6 tolerances, StepTolerance, the initial trust radius and barrier parameter."""
    options = optimiser_call['kwargs']['options']
    assert options['maxiter'] == 1000
    assert options['gtol'] == 1e-6
    assert options['xtol'] == 1e-10
    assert options['initial_tr_radius'] == pytest.approx(np.sqrt(DT_OLD.size), rel=1e-15)
    assert options['initial_barrier_parameter'] == 0.1


def test_the_iterations_are_displayed(optimiser_call):
    """'Display','iter' prints a line per iteration, which is trust-constr's verbose level 2."""
    assert optimiser_call['kwargs']['options']['verbose'] == 2


def test_the_gradient_is_analytic_and_the_hessian_quasi_newton(optimiser_call):
    """'SpecifyObjectiveGradient',true, and a quasi-Newton Hessian in place of 'lbfgs'."""
    kwargs = optimiser_call['kwargs']
    assert kwargs['jac'] is True
    assert isinstance(kwargs.get('hess'), BFGS)


def test_the_durations_are_bounded_below_by_zero_and_kept_feasible(optimiser_call):
    """lb=zeros(size(dt_old)), no upper bound, and fmincon's interior point honours bounds at every iterate."""
    bounds = optimiser_call['kwargs']['bounds']
    assert isinstance(bounds, Bounds)
    np.testing.assert_array_equal(np.broadcast_to(bounds.lb, DT_OLD.shape), np.zeros(DT_OLD.size))
    np.testing.assert_array_equal(np.broadcast_to(bounds.ub, DT_OLD.shape), np.full(DT_OLD.size, np.inf))
    assert np.all(np.broadcast_to(bounds.keep_feasible, DT_OLD.shape))


def test_the_total_duration_is_an_equality_constraint(optimiser_call):
    """Aeq=ones(size(dt_old))' and beq=sum(dt_old), as one linear equality."""
    (constraint,) = optimiser_call['kwargs']['constraints']
    assert isinstance(constraint, LinearConstraint)
    np.testing.assert_array_equal(np.atleast_2d(constraint.A), np.ones((1, DT_OLD.size)))
    np.testing.assert_array_equal(np.ravel(constraint.lb), [np.sum(DT_OLD)])
    np.testing.assert_array_equal(np.ravel(constraint.ub), [np.sum(DT_OLD)])


def test_the_answer_keeps_the_total_and_every_evaluation_is_feasible(optimiser_call):
    """sum(dt_new) equals sum(dt_old), and no duration the objective was asked about is negative."""
    dt_new = optimiser_call['result'].x

    assert np.sum(dt_new) == pytest.approx(np.sum(DT_OLD), rel=1e-12)
    assert np.min(dt_new) >= 0.0
    assert min(np.min(point) for point in optimiser_call['evaluated']) >= 0.0


def test_the_answer_agrees_with_matlabs_fmincon(optimiser_call):
    """dt_new is fmincon's to within the uncertainty its 1e-6 stopping test leaves."""
    dt_new = optimiser_call['result'].x
    scale = max(np.max(np.abs(dt_new)), np.max(np.abs(MATLAB_DT_NEW)))

    assert np.max(np.abs(dt_new - MATLAB_DT_NEW)) / scale < AGREEMENT_WITH_MATLAB


#: fmincon's OptimalityTolerance and ConstraintTolerance default, 1e-6.
FMINCON_OPTIMALITY_TOLERANCE = 1e-6


def _projected_gradient(objective, durations):
    """The objective's gradient less its mean: the part the sum constraint does not absorb."""
    _, gradient = objective(np.array(durations, dtype=float))
    gradient = np.ravel(np.asarray(gradient, dtype=float))
    return gradient - np.mean(gradient)


def test_the_answer_meets_fmincons_first_order_test(optimiser_call):
    """With no bound active, first-order optimality on sum(dt)=total is a gradient with equal entries."""
    dt_new = optimiser_call['result'].x

    # No duration sits on its bound, so the bound multipliers vanish
    assert np.min(dt_new) > 1.0

    # The Lagrangian gradient is then the projected gradient, held to fmincon's tolerance
    projected = _projected_gradient(optimiser_call['fun'], dt_new)
    assert np.max(np.abs(projected)) < FMINCON_OPTIMALITY_TOLERANCE


def test_matlabs_answer_meets_the_same_first_order_test(optimiser_call):
    """fmincon's own dt_new passes the test the example's answer is held to, so the test is fmincon's."""
    assert np.sum(MATLAB_DT_NEW) == pytest.approx(np.sum(DT_OLD), rel=1e-12)
    projected = _projected_gradient(optimiser_call['fun'], MATLAB_DT_NEW)
    assert np.max(np.abs(projected)) < FMINCON_OPTIMALITY_TOLERANCE


def test_the_answer_is_no_worse_a_minimum_than_matlabs(optimiser_call):
    """The fidelity at the example's dt_new is not above fmincon's by more than its stopping test allows."""
    fidelity_port, _ = optimiser_call['fun'](np.array(optimiser_call['result'].x, dtype=float))
    fidelity_matlab, _ = optimiser_call['fun'](MATLAB_DT_NEW.copy())

    # A projected gradient below 1e-6, over the smallest curvature along the constraint (1.7e-3 per
    # square microsecond), leaves the fidelity at most 0.5 * (1e-6)**2 / 1.7e-3 = 3e-10 above the optimum
    assert float(fidelity_port) - float(fidelity_matlab) < 1e-9
