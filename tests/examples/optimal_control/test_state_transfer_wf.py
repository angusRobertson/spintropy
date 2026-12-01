"""Tests for examples/optimal_control/state_transfer_wf.py.

The example ends, as state_transfer_wf.m does, with

    rho=shaped_pulse_xy(spin_system,H,control.operators,pulse,...
                        control.pulse_dt,rho_init,'expv-pwc');
    fidelity=real(rho_targ'*rho);
    report(spin_system,['Re[<target|rho(T)>] = ' num2str(fidelity)]);

and state_transfer_wf.m sets ``rho_targ=zeros(16,1); rho_targ(1)=1;``, so
MATLAB's fidelity is the 1x1 double ``real(rho(1))``. Here the target is a
dense (16, 1) array and ``shaped_pulse_xy`` returns a dense (16, 1) column in
zeeman-wavef, and numpy gives their product back as a (1, 1) ndarray, which
the example must reduce to a scalar before it reports it.

The example is in the minutes tier because of ``fmaxnewton``. With the
optimiser replaced by one that hands the random guess straight back, the rest
of it runs in well under a second, so the example itself is run, and the REAL
``shaped_pulse_xy`` produces the state that reaches the last line. Three things
are checked:

- the product the last line reduces really is (1, 1), so the run exercises the
  shape that needs the reduction;
- the fidelity line is printed, once, as a single number;
- that number is ``real(rho(1))``, the value the .m's own target makes of
  ``real(rho_targ'*rho)``.

Coverage: SCOPE31-PARTIAL -- the final report only. The optimisation is covered
only by the corpus run.
"""

from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest

from spintropy.examples.optimal_control import state_transfer_wf as module

#: num2str() prints a fidelity below one to five significant digits, so the
#: printed value is within half a unit in the fifth digit of the true one.
PRINTED_RTOL = 1e-4

#: The report line, the example's last statement.
FIDELITY_LINE = re.compile(r'^Re\[<target\|rho\(T\)>\] = (\S+)$', re.MULTILINE)


@pytest.fixture(scope='module')
def example_run():
    """Run state_transfer_wf() once with the optimiser replaced; return what reached the last line."""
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
            module.state_transfer_wf()
    finally:
        patch.undo()
    seen['stdout'] = printed.getvalue()
    return seen


def test_the_target_is_the_first_basis_state(example_run):
    """The target is state_transfer_wf.m's rho_targ=zeros(16,1); rho_targ(1)=1."""
    expected = np.zeros((16, 1))
    expected[0] = 1

    np.testing.assert_array_equal(example_run['control']['rho_targ'][0], expected)


def test_the_last_line_reduces_a_one_by_one_product(example_run):
    """The run reaches the shape that needs the reduction: a (1, 1) ndarray, where MATLAB has a scalar."""
    rho_targ = example_run['control']['rho_targ'][0]
    rho = example_run['rho']

    assert isinstance(rho, np.ndarray)
    assert rho.shape == (16, 1)
    assert (rho_targ.conj().T @ rho).shape == (1, 1)


def test_the_fidelity_is_printed_once_as_one_number(example_run):
    """The report line prints num2str() of a scalar, as state_transfer_wf.m does."""
    matches = FIDELITY_LINE.findall(example_run['stdout'])

    assert len(matches) == 1
    assert np.isfinite(float(matches[0]))


def test_the_printed_fidelity_is_the_real_part_of_the_first_amplitude(example_run):
    """With state_transfer_wf.m's target, its fidelity=real(rho_targ'*rho) is real(rho(1))."""
    expected = np.real(example_run['rho'][0, 0])

    printed = float(FIDELITY_LINE.findall(example_run['stdout'])[0])

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-12)
