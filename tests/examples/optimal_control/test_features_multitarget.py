"""Tests for examples/optimal_control/features_multitarget.py.

The example ends, as features_multitarget.m does, with

    rho=shaped_pulse_xy(spin_system,D{6}{1},control.operators,pulse,...
                        control.pulse_dt,cell2mat(control.rho_init),'expv-pwc');
    fidelity_a=real(control.rho_targ{1}'*rho(:,1));
    fidelity_b=real(control.rho_targ{2}'*rho(:,2));
    report(spin_system,['TT->SS: Re[<target|rho(T)>] = ' num2str(fidelity_a)]);
    report(spin_system,['TS->ST: Re[<target|rho(T)>] = ' num2str(fidelity_b)]);

In MATLAB each product is a 1x1 double. In Python each is a sparse (1, N) row
times a one-dimensional column of the dense (N, 2) array that
``shaped_pulse_xy`` returns, and numpy gives that product back as a (1,)
ndarray, which ``float()`` refuses for any array with ndim > 0 from NumPy 2.4
on. The example must reduce each product to a scalar before it reports it, or
it raises TypeError at its first report, after the optimisation has finished.

The example is in the hours tier because of ``fmaxnewton``. With the optimiser
replaced by one that hands the random guess straight back, the rest of it runs
in a few seconds, so the example itself is run, and the REAL
``shaped_pulse_xy`` produces the states that reach the last lines. For each of
the two transfers:

- the product the report reduces really is (1,), so the run exercises the
  shape that ``float()`` refuses;
- the fidelity line is printed, once, as a single number;
- that number is ``real(rho_targ{k}'*rho(:,k))`` worked out independently, as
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

from spintropy.examples.optimal_control import features_multitarget as module

#: num2str() prints a fidelity below one to five significant digits, so the
#: printed value is within half a unit in the fifth digit of the true one.
PRINTED_RTOL = 1e-4

#: The two transfers, in the order features_multitarget.m reports them: the
#: label of the report line and the column of rho / the target it projects.
TRANSFERS = [('TT->SS', 0), ('TS->ST', 1)]


def _dense(x):
    """A dense ndarray of a sparse matrix or an array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _fidelity_line(label):
    """The report line of one transfer, as features_multitarget.m prints it."""
    return re.compile(r'^' + re.escape(label) + r': Re\[<target\|rho\(T\)>\] = (\S+)$', re.MULTILINE)


@pytest.fixture(scope='module')
def example_run():
    """Run features_multitarget() once with the optimiser replaced; return what reached the last lines."""
    seen: dict = {}
    real_optimcon = module.optimcon
    real_shaped_pulse_xy = module.shaped_pulse_xy

    def recording_optimcon(spin_system, control):
        seen['control'] = control
        return real_optimcon(spin_system, control)

    def guess_returned_as_optimum(spin_system, cost_function, guess):
        return np.asarray(guess, dtype=float), None

    def recording_shaped_pulse_xy(*args):
        answer = real_shaped_pulse_xy(*args)
        seen['rho'] = answer[0]
        return answer

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'optimcon', recording_optimcon)
    patch.setattr(module, 'fmaxnewton', guess_returned_as_optimum)
    patch.setattr(module, 'shaped_pulse_xy', recording_shaped_pulse_xy)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            module.features_multitarget()
    finally:
        patch.undo()
    seen['stdout'] = printed.getvalue()
    return seen


@pytest.mark.parametrize(('label', 'k'), TRANSFERS)
def test_each_report_reduces_a_one_element_product(example_run, label, k):
    """The run reaches the shape that ``float()`` refuses: a (1,) ndarray, where MATLAB has a scalar."""
    rho_targ = example_run['control']['rho_targ'][k]
    rho = example_run['rho']

    assert isinstance(rho, np.ndarray)
    assert rho.shape == (rho_targ.shape[0], 2)
    assert (rho_targ.conj().T @ rho[:, k]).shape == (1,)


@pytest.mark.parametrize(('label', 'k'), TRANSFERS)
def test_each_fidelity_is_printed_once_as_one_number(example_run, label, k):
    """The two reports of features_multitarget.m print num2str() of a scalar."""
    matches = _fidelity_line(label).findall(example_run['stdout'])

    assert len(matches) == 1
    assert np.isfinite(float(matches[0]))


@pytest.mark.parametrize(('label', 'k'), TRANSFERS)
def test_each_printed_fidelity_is_the_real_part_of_its_overlap(example_run, label, k):
    """features_multitarget.m computes real(control.rho_targ{k}'*rho(:,k)), ' the conjugate transpose."""
    rho_targ = _dense(example_run['control']['rho_targ'][k]).ravel()
    rho = _dense(example_run['rho'])[:, k]
    expected = np.real(np.vdot(rho_targ, rho))

    printed = float(_fidelity_line(label).findall(example_run['stdout'])[0])

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-12)
