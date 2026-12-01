"""Tests for examples/optimal_control/features_trapezium.py.

The example ends, as features_trapezium.m does, by stepping the state
through the piecewise-linear pulse with ``step()`` and then

    fidelity=real(rho_targ'*rho);
    report(spin_system,['Re[<target|rho(T)>] = ' num2str(fidelity)]);

In MATLAB ``rho_targ'*rho`` is a 1x1 double. In Python it is a sparse (1, N)
row times the dense (N, 1) column that ``step()`` returns, and numpy gives that
product back as a (1, 1) ndarray, which ``float()`` refuses for any array with
ndim > 0 from NumPy 2.4 on. The example must reduce it to a scalar before it
reports the fidelity, or it raises TypeError on its last statement, after the
optimisation has finished.

The example is in the minutes tier because of ``fmaxnewton``. With the
optimiser replaced by one that hands the random guess straight back, the rest
of it runs in about a second, so the example itself is run, and the REAL
``step()`` produces the state that reaches the last line. Three things are
checked:

- the product the last line reduces really is (1, 1), so the run exercises the
  shape that ``float()`` refuses;
- the fidelity line is printed, once, as a single number;
- that number is ``real(rho_targ'*rho)`` worked out independently, as
  ``np.vdot`` of the dense target and final state.

Coverage: SCOPE31-PARTIAL -- the final report only. The optimisation is covered
only by the corpus run.
"""

from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.examples.optimal_control import features_trapezium as module

#: num2str() prints a fidelity below one to five significant digits, so the
#: printed value is within half a unit in the fifth digit of the true one.
PRINTED_RTOL = 1e-4

#: The report line, the last statement of features_trapezium.m.
FIDELITY_LINE = re.compile(r'^Re\[<target\|rho\(T\)>\] = (\S+)$', re.MULTILINE)

#: The number of slices: features_trapezium.m sets control.pulse_dt=2e-4*ones(1,50).
NSLICES = 50


def _dense(x):
    """A dense ndarray of a sparse matrix or an array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


@pytest.fixture(scope='module')
def example_run():
    """Run features_trapezium() once with the optimiser replaced; return what reached the last line."""
    seen: dict = {'steps': 0}
    real_optimcon = module.optimcon
    real_step = module.step

    def recording_optimcon(spin_system, control):
        seen['control'] = control
        return real_optimcon(spin_system, control)

    def guess_returned_as_optimum(spin_system, cost_function, guess):
        return np.asarray(guess, dtype=float), None

    def recording_step(*args):
        answer = real_step(*args)
        seen['rho'] = answer
        seen['steps'] += 1
        return answer

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'optimcon', recording_optimcon)
    patch.setattr(module, 'fmaxnewton', guess_returned_as_optimum)
    patch.setattr(module, 'step', recording_step)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            module.features_trapezium()
    finally:
        patch.undo()
    seen['stdout'] = printed.getvalue()
    return seen


def test_the_last_line_reduces_a_one_by_one_product(example_run):
    """The run reaches the shape that ``float()`` refuses: a (1, 1) ndarray, where MATLAB has a scalar."""
    rho_targ = example_run['control']['rho_targ'][0]
    rho = example_run['rho']

    assert example_run['steps'] == NSLICES
    assert isinstance(rho, np.ndarray)
    assert rho.shape == (rho_targ.shape[0], 1)
    assert (rho_targ.conj().T @ rho).shape == (1, 1)


def test_the_fidelity_is_printed_once_as_one_number(example_run):
    """The last statement of features_trapezium.m reports num2str() of a scalar."""
    matches = FIDELITY_LINE.findall(example_run['stdout'])

    assert len(matches) == 1
    assert np.isfinite(float(matches[0]))


def test_the_printed_fidelity_is_the_real_part_of_the_overlap(example_run):
    """features_trapezium.m computes fidelity=real(rho_targ'*rho), with ' the conjugate transpose."""
    rho_targ = _dense(example_run['control']['rho_targ'][0]).ravel()
    rho = _dense(example_run['rho']).ravel()
    expected = np.real(np.vdot(rho_targ, rho))

    printed = float(FIDELITY_LINE.findall(example_run['stdout'])[0])

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-12)
