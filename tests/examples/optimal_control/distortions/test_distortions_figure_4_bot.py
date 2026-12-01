"""Tests for examples/optimal_control/distortions/distortions_figure_4_bot.py.

distortions_figure_4_bot.m builds the amplifier-saturation ensemble as a
5x1 cell -- ``control.distortion=cell(numel(sat_factor),1)`` with one
``@(w)amp_tanh(w,sat_factor(n))`` per ROW. The kernel reads rows as ensemble
members and columns as stages applied in sequence: ``ens_catalog.m`` takes
``n_distortions=size(control.distortion,1)``, ``ens_block.m``'s ``% Apply waveform
distortions`` block loops ``k=1:size(control.distortion,2)``, and ``optimcon.m``
reports the column count as its 'Waveform distortion stage count' report line and
the row count as its 'Waveform distortion ensemble size' report line. So
GRAPE averages the fidelity over five members, each saturated ONCE, at 0.9,
0.95, 1.0, 1.05 and 1.1 x ``mean(control.pwr_levels)``.

Python stores a MATLAB cell matrix as a list of rows, and reads a flat list as
ONE row (ens_block, DIV 30572a3659a02b592f6ff0). Five bare partials in a flat
list would make optimcon see one member of five stages, and every iteration
would optimise the waveform against a five-fold compounded tanh.

The example as written is in the hours tier (an LBFGS-GRAPE run, then a 41 x 41
parfor scan), so it runs here only as far as ``optimcon()``: ``fmaxnewton`` is
replaced by a stand-in that records the spin system it is handed and stops the
run. Everything before that -- create, basis, the states, the operators, the
drift and optimcon itself -- is the real code, about three seconds on one core.
Checked:

- optimcon reports MATLAB's stage count 1 and ensemble size 5;
- the ensemble catalog has 5 on its distortion axis: 3 state pairs x 5 power
  levels x 5 distortions = 75 cases, the distortion index the slowest-varying
  column, as ``ens_catalog.m`` orders it;
- each member is a chain of exactly one stage, and that stage is ``amp_tanh``
  at the member's own saturation factor.

Coverage: SCOPE31-PARTIAL -- the distortion ensemble. The optimisation and the
infidelity scan are covered only by the corpus run.
"""

from __future__ import annotations

import contextlib
import io

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest

from spintropy import amp_tanh
from spintropy.examples.optimal_control.distortions import distortions_figure_4_bot as module

# The power levels and saturation factors of distortions_figure_4_bot.m
PWR_LEVELS = 2 * np.pi * np.linspace(50e3, 70e3, 5)
SAT_FACTORS = np.linspace(0.9, 1.1, 5) * np.mean(PWR_LEVELS)

# A two-row (X, Y) waveform in rad/s, strong enough that tanh saturation bites
WAVEFORM = 2 * np.pi * np.array([[60e3, -45e3, 10e3, 75e3], [-20e3, 55e3, 70e3, 5e3]])


class _StopBeforeTheOptimiser(Exception):
    """Raised by the fmaxnewton stand-in once it has the spin system."""


@pytest.fixture(scope='module')
def housekeeping():
    """The spin system the example hands fmaxnewton, and optimcon's console report."""
    handed = {}

    def fmaxnewton_stand_in(spin_system, cost_function, guess):
        handed['spin_system'] = spin_system
        raise _StopBeforeTheOptimiser

    console = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'fmaxnewton', fmaxnewton_stand_in)
        with contextlib.redirect_stdout(console), pytest.raises(_StopBeforeTheOptimiser):
            module.distortions_figure_4_bot()
    return handed['spin_system'], console.getvalue()


def _reported(report, label):
    """The value optimcon printed against one padded report label."""
    lines = [line for line in report.splitlines() if f' {label} ' in line]
    assert len(lines) == 1, f'expected one "{label}" line in the optimcon report, found {len(lines)}'
    return lines[0].split()[-1]


def test_optimcon_reports_one_stage(housekeeping):
    """optimcon.m's 'Waveform distortion stage count' report line: size(control.distortion,2) of a 5x1 cell is 1."""
    _, report = housekeeping
    assert _reported(report, 'Waveform distortion stage count') == '1'


def test_optimcon_reports_five_members(housekeeping):
    """optimcon.m's 'Waveform distortion ensemble size' report line: size(control.distortion,1) of a 5x1 cell is 5."""
    _, report = housekeeping
    assert _reported(report, 'Waveform distortion ensemble size') == '5'


def test_the_catalog_has_five_distortions(housekeeping):
    """The ens_catalog.m catalog: 3 x 1 x 5 x 1 x 1 x 5 = 75 cases, distortion index slowest."""
    spin_system, _ = housekeeping
    control = spin_system['control']
    np.testing.assert_array_equal(control['ens_sizes'], [3, 1, 5, 1, 1, 5])
    assert control['catalog'].shape == (75, 6)
    np.testing.assert_array_equal(control['catalog'][:, 5], np.repeat(np.arange(1, 6), 15))


def test_each_member_is_one_tanh_at_its_own_saturation(housekeeping):
    """Row n of the 5x1 cell is @(w)amp_tanh(w,sat_factor(n)), applied once."""
    spin_system, _ = housekeeping
    distortion = spin_system['control']['distortion']
    assert len(distortion) == len(SAT_FACTORS)
    for chain, sat_factor in zip(distortion, SAT_FACTORS):
        assert isinstance(chain, list) and len(chain) == 1
        expected, _ = amp_tanh(WAVEFORM, sat_factor)
        actual, _ = chain[0](WAVEFORM)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
