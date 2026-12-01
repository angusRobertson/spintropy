"""Tests for examples/fitting/fluoroalkanes/difluoropropane.py.

difluoropropane.m is the one fluoroalkanes example that fits with ``fminunc``
rather than ``fminsearch``:

    options=optimset('Display','iter','MaxIter',5000,'MaxFunEvals',Inf);
    answer=fminunc(@(x)errfun(...,x),guess,options);

``optimset`` names no ``Algorithm``, so ``fminunc`` runs its default. In MATLAB
R2026a, ``optimoptions('fminunc').Algorithm`` is ``quasi-newton``, which
MATLAB's ``fminunc`` documentation describes as BFGS updates with a line search;
the gradients are forward differences because no gradient is supplied.
``scipy.optimize.fmin``, the derivative-free Nelder-Mead simplex, is
``fminsearch``'s algorithm and not this one. Every other ``fminunc`` in
spintropy -- ``experiments/pseudocon/{chi_eff,ilpcs,ippcs,pcs2chi,pms2chi}`` and
``etc/data_processing/autophase`` -- is ``minimize(..., method='BFGS')``.

The gradient step is MATLAB's too. The same documentation gives ``fminunc``'s
defaults as forward differences, a relative step of ``sqrt(eps)`` and a
``TypicalX`` of ones, so coordinate ``i`` is stepped by
``sqrt(eps)*sign'(x_i)*max(|x_i|,1)``. SciPy 1.17.0 takes exactly that step with
``jac='2-point'`` (``_numdiff._compute_absolute_step`` with ``rel_step=None``)
and an absolute ``1.49e-8`` with ``jac=None``, which at this guess is a smaller
step than MATLAB's for four of the six parameters.

The example is in the hours tier, so the fit is not run. The optimiser and the
capture are replaced by recorders: the fake ``minimize`` never evaluates the
objective, so no spin system is built, and the fake ``fmin`` only records that
it was reached, so that an example that reaches for the simplex fails here
instead of running a multi-hour fit. The arguments the example passed are
then replayed through the real ``scipy.optimize.minimize`` on a cheap stand-in
objective, and the points it evaluates are compared against the points
MATLAB's ``fminunc`` evaluates.

Coverage: SCOPE31-PARTIAL -- the optimiser call only. The error functional and
the fit are covered only by the corpus run.
"""

from __future__ import annotations

import struct

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.optimize import minimize as scipy_minimize

from spintropy.examples.fitting.fluoroalkanes import difluoropropane as module

# The .m's starting guess
GUESS = [0.3023, 1.1605, 0.7390, 47.0061, 5.7870, 25.7705]

# The first seven points MATLAB R2026a's fminunc evaluates from GUESS, as num2hex, with the .m's optimset
# options and an objective that records its argument. The first is GUESS; call k+1 steps coordinate k
# fmt: off
FMINUNC_FIRST_POINTS_HEX = [
    '3fd358e219652bd4 3ff2916872b020c5 3fe7a5e353f7ced9 404780c7e28240b8 401725e353f7ced9 4039c53f7ced9168',
    '3fd358e229652bd4 3ff2916872b020c5 3fe7a5e353f7ced9 404780c7e28240b8 401725e353f7ced9 4039c53f7ced9168',
    '3fd358e219652bd4 3ff2916877547ae2 3fe7a5e353f7ced9 404780c7e28240b8 401725e353f7ced9 4039c53f7ced9168',
    '3fd358e219652bd4 3ff2916872b020c5 3fe7a5e35bf7ced9 404780c7e28240b8 401725e353f7ced9 4039c53f7ced9168',
    '3fd358e219652bd4 3ff2916872b020c5 3fe7a5e353f7ced9 404780c7e86272b1 401725e353f7ced9 4039c53f7ced9168',
    '3fd358e219652bd4 3ff2916872b020c5 3fe7a5e353f7ced9 404780c7e28240b8 401725e359c147ae 4039c53f7ced9168',
    '3fd358e219652bd4 3ff2916872b020c5 3fe7a5e353f7ced9 404780c7e28240b8 401725e353f7ced9 4039c53f835ee147',
]
# fmt: on


def _from_num2hex(row: str) -> np.ndarray:
    """MATLAB num2hex prints a double big-endian; decode a space-separated row of them."""
    return np.array([struct.unpack('>d', bytes.fromhex(word))[0] for word in row.split()])


FMINUNC_FIRST_POINTS = np.array([_from_num2hex(row) for row in FMINUNC_FIRST_POINTS_HEX])


class _FirstGradientTaken(Exception):
    """Raised by the stand-in objective once f(x0) and one forward difference per coordinate are in."""


def _first_points(**kwargs) -> np.ndarray:
    """The first 1 + len(GUESS) points scipy's minimize evaluates from GUESS, called with `kwargs`."""
    calls: list = []

    def objective(x):
        if len(calls) == 1 + len(GUESS):
            raise _FirstGradientTaken
        calls.append(np.array(x, dtype=float, copy=True))
        return float(np.sum((np.asarray(x) - 1.0) ** 2))

    with pytest.raises(_FirstGradientTaken):
        scipy_minimize(objective, np.array(GUESS), **kwargs)
    return np.array(calls)


@pytest.fixture(scope='module')
def recorded():
    """Run difluoropropane() once with the optimiser replaced; return what reached it and the capture.

    The fake `minimize` hands back an OptimizeResult whose `x` is `x0 * 1.01`,
    a vector nothing else produces, so the test can tell `result.x` from the
    result object and from the starting point.
    """
    seen: dict = {'minimize': [], 'fmin': []}

    def fake_minimize(fun, x0, *args, **kwargs):
        seen['minimize'].append({'x0': np.array(x0, dtype=float, copy=True), 'args': args, 'kwargs': dict(kwargs)})
        return OptimizeResult(x=np.asarray(x0, dtype=float) * 1.01, success=True)

    def fake_fmin(func, x0, *args, **kwargs):
        seen['fmin'].append({'x0': np.array(x0, dtype=float, copy=True), 'args': args, 'kwargs': dict(kwargs)})
        return np.asarray(x0, dtype=float)

    def fake_capture(**outputs):
        seen['capture'] = {name: np.array(value, copy=True) for name, value in outputs.items()}

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'minimize', fake_minimize, raising=False)
    patch.setattr(module, 'fmin', fake_fmin, raising=False)
    patch.setattr(module, 'spinach_capture', fake_capture)
    plt.close('all')
    try:
        module.difluoropropane()
    finally:
        plt.close('all')
        patch.undo()
    return seen


def _the_minimize_call(recorded) -> dict:
    """The one call the example made to `minimize`, asserted to be exactly one."""
    assert len(recorded['minimize']) == 1, f'minimize was called {len(recorded["minimize"])} times'
    return recorded['minimize'][0]


def test_the_simplex_is_not_used(recorded):
    """fminunc is not fminsearch: scipy's Nelder-Mead `fmin` must not be reached at all."""
    assert recorded['fmin'] == []


def test_the_fit_is_one_bfgs_minimize_from_the_m_guess(recorded):
    """fminunc's default 'quasi-newton' algorithm is BFGS, started from difluoropropane.m's `guess`."""
    call = _the_minimize_call(recorded)

    assert call['kwargs'].get('method') == 'BFGS'
    np.testing.assert_array_equal(call['x0'], GUESS)


def test_the_gradient_is_matlabs_relative_forward_difference(recorded):
    """optimset sets no GradObj, so fminunc takes forward differences with a relative step.

    That is ``jac='2-point'`` with no ``finite_diff_rel_step`` override, which
    steps by ``sqrt(eps)*sign'(x)*max(|x|,1)`` as fminunc does. Leaving `jac`
    out selects SciPy's absolute step instead.
    """
    call = _the_minimize_call(recorded)

    assert call['kwargs'].get('jac') == '2-point'
    assert 'finite_diff_rel_step' not in call['kwargs'].get('options', {})
    assert call['args'] == ()


def test_the_gradient_is_taken_at_the_points_fminunc_takes_it(recorded):
    """Replayed through the real `minimize`, the example's arguments evaluate MATLAB's first seven points exactly.

    f(guess), then guess stepped along each coordinate in turn: bit-identical to
    what fminunc evaluated in MATLAB R2026a from the same guess with the same options.
    """
    call = _the_minimize_call(recorded)

    points = _first_points(**call['kwargs'])

    np.testing.assert_array_equal(points, FMINUNC_FIRST_POINTS)


def test_scipys_default_step_is_not_fminuncs():
    """Why the keyword matters: with no `jac`, SciPy steps every coordinate by an absolute 1.49e-8.

    fminunc's step is ``sqrt(eps)*max(|x|,1)``, so the two agree only on the two
    parameters with ``|x| <= 1`` (0.3023 and 0.7390); for 47.0061 SciPy's step
    is 47 times smaller.
    """
    points = _first_points(method='BFGS')

    steps = np.diag(points[1:] - points[0])
    agrees = np.all(points == FMINUNC_FIRST_POINTS, axis=1)

    np.testing.assert_allclose(steps, np.sqrt(np.finfo(float).eps), rtol=1e-6, atol=0)
    assert agrees.tolist() == [True, True, False, True, False, False, False]


def test_the_m_options_are_carried_over(recorded):
    """optimset('Display','iter','MaxIter',5000,...): an iteration cap of 5000 and a report.

    MaxFunEvals=Inf has no counterpart to carry: scipy's BFGS has no
    function-evaluation cap.
    """
    options = _the_minimize_call(recorded)['kwargs'].get('options', {})

    assert options.get('maxiter') == 5000
    assert options.get('disp') is True


def test_the_answer_is_the_minimiser_x(recorded):
    """answer=fminunc(...) is the returned point: OptimizeResult.x, not the result object or the guess."""
    np.testing.assert_allclose(recorded['capture']['answer'], np.array(GUESS) * 1.01, rtol=1e-15, atol=0)
