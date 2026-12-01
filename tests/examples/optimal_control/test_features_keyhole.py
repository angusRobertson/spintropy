"""Tests for examples/optimal_control/features_keyhole.py.

The example ends, as features_keyhole.m does, with

    rho=shaped_pulse_xy(spin_system,D,control.operators,pulse,...
                        control.pulse_dt,rho_init,'expv-pwc');
    fidelity=real(rho_targ'*rho);
    report(spin_system,['Re[<target|rho(T)>] = ' num2str(fidelity)]);

In MATLAB ``rho_targ'*rho`` is a 1x1 double. In Python it is a sparse (1, N)
row times the dense (N, 1) column that ``shaped_pulse_xy`` returns, and numpy
gives that product back as a (1, 1) ndarray. The example reduces it with
``.item()`` and passes the scalar to ``num2str``. Neither shortcut works:
``num2str`` refuses an array with more than one dimension on every NumPy
release, and ``float()`` of a (1, 1) array is deprecated from NumPy 1.25 and
refused from NumPy 2.4, where the example would raise on its last statement,
after the whole optimisation.

The example is in the minutes tier because of ``fmaxnewton``. With the
optimiser replaced by one that hands the random guess straight back, the rest
of it runs in about a second, so the example itself is run, and the REAL
``shaped_pulse_xy`` produces the state that reaches the last line. Two things
are set for that run only:

- NumPy's deprecation of the ndim > 0 conversion is made an error, so that a
  ``float()`` of the (1, 1) product fails here on every NumPy release that
  deprecates it, and not only on those that refuse it;
- ``SPINTROPY_SERIAL=1``, so that no worker pool is started under that error
  filter: a pool keeps the filters it was started under, and would carry this
  one into later tests.

Three things are checked:

- the product the last line reduces really is (1, 1), so the run exercises the
  shape that fails rather than one that never did;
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
import warnings

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.examples.optimal_control import features_keyhole as module

#: num2str() prints a number below ten to five significant digits, so the
#: printed value is within half a unit in the fifth digit of the true one.
PRINTED_RTOL = 1e-4

#: The report line that ends features_keyhole.m.
FIDELITY_LINE = re.compile(r'^Re\[<target\|rho\(T\)>\] = (\S+)$', re.MULTILINE)

#: The start of the warning NumPy 1.25 to 2.3 give for float() of an array with ndim > 0.
NDIM_CONVERSION_WARNING = 'Conversion of an array with ndim > 0 to a scalar'


def _dense(x):
    """A dense ndarray of a sparse matrix or an array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


@pytest.fixture(scope='module')
def example_run():
    """Run features_keyhole() once with the optimiser replaced; return what reached the last line."""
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
        seen['shaped_pulse_xy_args'] = args
        seen['rho'] = answer[0]
        return answer

    # Serial, so that no worker pool inherits the error filter below
    patch = pytest.MonkeyPatch()
    patch.setenv('SPINTROPY_SERIAL', '1')
    patch.setattr(module, 'optimcon', recording_optimcon)
    patch.setattr(module, 'fmaxnewton', guess_returned_as_optimum)
    patch.setattr(module, 'shaped_pulse_xy', recording_shaped_pulse_xy)
    printed = io.StringIO()
    try:
        # A float() of the (1, 1) product raises here wherever NumPy deprecates it
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=NDIM_CONVERSION_WARNING, category=DeprecationWarning)
            with contextlib.redirect_stdout(printed):
                module.features_keyhole()
    finally:
        patch.undo()
    seen['stdout'] = printed.getvalue()
    return seen


def test_the_last_line_reduces_a_one_by_one_product(example_run):
    """The run reaches the shape that fails: a (1, 1) ndarray, where MATLAB has a scalar."""
    rho_targ = example_run['control']['rho_targ'][0]
    rho = example_run['rho']

    assert isinstance(rho, np.ndarray)
    assert rho.shape == (rho_targ.shape[0], 1)
    assert (rho_targ.conj().T @ rho).shape == (1, 1)


def test_the_fidelity_is_printed_once_as_one_number(example_run):
    """features_keyhole.m reports num2str() of a scalar."""
    matches = FIDELITY_LINE.findall(example_run['stdout'])

    assert len(matches) == 1
    assert np.isfinite(float(matches[0]))


def test_the_printed_fidelity_is_the_real_part_of_the_overlap(example_run):
    """fidelity=real(rho_targ'*rho), with ' the conjugate transpose."""
    rho_targ = _dense(example_run['control']['rho_targ'][0]).ravel()
    rho = _dense(example_run['rho']).ravel()
    expected = np.real(np.vdot(rho_targ, rho))

    printed = float(FIDELITY_LINE.findall(example_run['stdout'])[0])

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-12)


def test_the_printed_fidelity_matches_a_propagation_by_dense_matrix_exponentials(example_run):
    """The printed number is real(<target|rho(T)>) for rho(T) found without shaped_pulse_xy.

    A piecewise-constant pulse takes rho to prod_k expm(-i*(H + sum_c a_c(k)*C_c)*dt_k)
    acting on rho_init, the product ordered in time. That identity is evaluated
    here with dense scipy.linalg.expm on the drift, controls, amplitudes and slice
    durations the example handed to shaped_pulse_xy, so the check holds however
    the Krylov propagation inside shaped_pulse_xy is written.
    """
    import scipy.linalg

    _, drift, controls, amplitudes, slice_durs, rho_init, method = example_run['shaped_pulse_xy_args']
    assert method == 'expv-pwc'

    # Step the initial state through every slice of the pulse
    drift = _dense(drift).astype(complex)
    controls = [_dense(control) for control in controls]
    rho = _dense(rho_init).astype(complex).ravel()
    for k, duration in enumerate(np.ravel(slice_durs)):
        generator = drift + sum(amplitudes[c][k] * controls[c] for c in range(len(controls)))
        rho = scipy.linalg.expm(-1j * generator * duration) @ rho

    # The overlap with the target, as features_keyhole.m forms it
    rho_targ = _dense(example_run['control']['rho_targ'][0]).ravel()
    expected = np.real(np.vdot(rho_targ, rho))

    printed = float(FIDELITY_LINE.findall(example_run['stdout'])[0])

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-6)
