"""Tests for examples/optimal_control/state_transfer_m2s.py.

Three things the example does after the optimisation are checked:

- **The acquisitions keep the transmitter.** state_transfer_m2s.m sets
  ``parameters.spins={'1H'}; parameters.offset=2670;`` for ``frqoffset``, and
  its acquisition block only ADDS fields to that struct. So both
  ``liquid(spin_system,@hp_acquire,parameters,'nmr')`` calls and both
  ``plot_1d`` calls see spins 1H and a 2670 Hz offset. ``liquid()`` needs
  ``spins`` to build its default offset, and without ``offset`` it would
  default the offset to zero without complaint, moving both plot axes by
  2670 Hz.
- **``xlim tight``.** Both plots end with ``xlim tight; ylim([-40 40]);``, and
  each panel must keep its x limits tight at the data extent, with x
  autoscaling on and the reversed axis that ``plot_1d`` gives it.
  ``plt.xlim('tight')`` does not do that: matplotlib unpacks the string as
  ``left, right = 'tight'`` and raises ``ValueError``.
- **The fidelity is a scalar.** The .m reads
  ``rho=homospoil(...); fidelity=real(rho_targ'*rho);`` and reports
  ``num2str(fidelity)``. Here the product is a sparse (1, N) row times
  homospoil's dense (N, 1) column, a (1, 1) ndarray, which the example must
  reduce to a scalar: ``float()`` of it raises TypeError under NumPy 2.4, and
  ``spinach_capture(fidelity=...)`` would record a (1, 1) array where MATLAB
  has a scalar.

The example is in the hours tier because of ``fmaxnewton`` (``max_iter`` 3000).
With the optimiser replaced by one that hands the initial guess straight back,
everything after it runs for real: the two ``liquid()`` acquisitions, the
``shaped_pulse_xy`` test simulation, ``homospoil`` and both plots. So the
example itself is run and checked.

Coverage: SCOPE31-PARTIAL -- everything after the optimisation. The
optimisation is covered only by the corpus run.
"""

from __future__ import annotations

import contextlib
import io
import re

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.examples.optimal_control import state_transfer_m2s as module

#: The transmitter the .m sets for frqoffset, still on the struct when both liquid() calls run
SPINS = ['1H']
OFFSET = 2670

#: The acquisition block's parameters.sweep=1000; parameters.zerofill=4096
SWEEP = 1000
ZEROFILL = 4096

#: ft_axis() for an even point count takes offset+linspace(-sweep/2,sweep/2,npoints+1)
#: and drops the last point, so the axis runs from offset-sweep/2 to
#: offset+sweep/2-sweep/npoints.
AXIS_EXTENT = (OFFSET - SWEEP / 2, OFFSET + SWEEP / 2 - SWEEP / ZEROFILL)

#: num2str() prints a fidelity below one to five significant digits, so the
#: printed value is within half a unit in the fifth digit of the true one.
PRINTED_RTOL = 1e-4

#: The report line, printed after the test simulation
FIDELITY_LINE = re.compile(r'^Re\[<target\|rho\(T\)>\] = (\S+)$', re.MULTILINE)


def _dense(x):
    """A dense ndarray of a sparse matrix or an array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


@pytest.fixture(scope='module')
def example_run():
    """Run state_transfer_m2s() once with the optimiser replaced; return what it handed on and drew."""
    seen: dict = {'liquid': []}
    real_optimcon = module.optimcon
    real_liquid = module.liquid
    real_homospoil = module.homospoil

    def recording_optimcon(spin_system, control):
        seen['control'] = control
        return real_optimcon(spin_system, control)

    def guess_returned_as_optimum(spin_system, cost_function, guess):
        return np.asarray(guess, dtype=float), None

    def recording_liquid(spin_system, pulse_sequence, parameters, assumptions):
        seen['liquid'].append(dict(parameters))
        return real_liquid(spin_system, pulse_sequence, parameters, assumptions)

    def recording_homospoil(spin_system, rho, zqc_flag):
        answer = real_homospoil(spin_system, rho, zqc_flag)
        seen['spoiled'] = answer
        return answer

    def recording_capture(**outputs):
        seen['captured'] = outputs

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'optimcon', recording_optimcon)
    patch.setattr(module, 'fmaxnewton', guess_returned_as_optimum)
    patch.setattr(module, 'liquid', recording_liquid)
    patch.setattr(module, 'homospoil', recording_homospoil)
    patch.setattr(module, 'spinach_capture', recording_capture)
    plt.close('all')
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            module.state_transfer_m2s()
        seen['panels'] = [
            {
                'xlim': ax.get_xlim(),
                'ylim': ax.get_ylim(),
                'inverted': ax.xaxis_inverted(),
                'autoscale': ax.get_autoscalex_on(),
                'xdata': np.asarray(ax.lines[0].get_xdata()),
            }
            for ax in plt.gcf().axes
        ]
    finally:
        plt.close('all')
        patch.undo()
    seen['stdout'] = printed.getvalue()
    return seen


def test_both_acquisitions_see_the_transmitter_of_line_52(example_run):
    """The frqoffset struct is extended, not replaced, so spins and offset reach both liquid() calls."""
    assert len(example_run['liquid']) == 2
    for parameters in example_run['liquid']:
        assert parameters['spins'] == SPINS
        assert parameters['offset'] == OFFSET


def test_the_second_acquisition_changes_only_the_starting_state(example_run):
    """rho0 is rho_init, then the spoiled state; every other field of the two acquisitions is shared."""
    first, second = example_run['liquid']

    assert first['rho0'] is example_run['control']['rho_init'][0]
    assert second['rho0'] is example_run['spoiled']
    assert set(first) == set(second)
    for key in set(first) - {'rho0'}:
        assert second[key] is first[key]


def test_both_panels_are_drawn_on_the_offset_axis(example_run):
    """plot_1d gets the 2670 Hz offset too, so the axis is ft_axis(2670,1000,4096), not one around zero."""
    assert len(example_run['panels']) == 2
    for panel in example_run['panels']:
        xdata = panel['xdata']
        assert (xdata.min(), xdata.max()) == pytest.approx(AXIS_EXTENT, rel=1e-12)


def test_both_panels_have_tight_automatic_x_limits(example_run):
    """xlim tight: limits at the data extent, x autoscaling on, plot_1d's reversed x axis kept."""
    assert len(example_run['panels']) == 2
    for panel in example_run['panels']:
        assert sorted(panel['xlim']) == pytest.approx(AXIS_EXTENT, rel=1e-12)
        assert panel['autoscale']
        assert panel['inverted']
        assert panel['ylim'] == (-40, 40)


def test_the_last_projection_reduces_a_one_by_one_product(example_run):
    """The run reaches the shape that needs the reduction, a (1, 1) ndarray where MATLAB has a scalar."""
    rho_targ = example_run['control']['rho_targ'][0]
    rho = example_run['spoiled']

    assert isinstance(rho, np.ndarray)
    assert rho.shape == (rho_targ.shape[0], 1)
    assert (rho_targ.conj().T @ rho).shape == (1, 1)


def test_the_fidelity_is_printed_once_as_one_number(example_run):
    """The report line prints num2str() of a scalar, as state_transfer_m2s.m does."""
    matches = FIDELITY_LINE.findall(example_run['stdout'])

    assert len(matches) == 1
    assert np.isfinite(float(matches[0]))


def test_the_fidelity_is_the_real_part_of_the_overlap_with_the_spoiled_state(example_run):
    """The fidelity is state_transfer_m2s.m's real(rho_targ'*rho), printed and captured as a scalar."""
    rho_targ = _dense(example_run['control']['rho_targ'][0]).ravel()
    rho = _dense(example_run['spoiled']).ravel()
    expected = np.real(np.vdot(rho_targ, rho))

    printed = float(FIDELITY_LINE.findall(example_run['stdout'])[0])
    captured = example_run['captured']['fidelity']

    assert printed == pytest.approx(expected, rel=PRINTED_RTOL, abs=1e-12)
    assert np.ndim(captured) == 0
    assert captured == pytest.approx(expected, rel=1e-12, abs=1e-15)
