"""Tests for examples/fundamentals/quadratures/grid_quality.py.

grid_quality.m loads twenty-one integration grids from kernel/grids with
MATLAB's load and evaluates each with grid_test. The evaluation is nearly all
of the example's cost, more than two hours on one core, so grid_test is
replaced here by a recorder. What is checked is what the example decides for
itself: which grids it loads and in which order, with which ranks and which
function family, that each grid reaches grid_test whole and as doubles, as
MATLAB's load gives every column, and what it captures.

Two of those grids are why the loads go through matload:

- rep_3ang_12800pts.mat, the last three-angle grid, is a version 7.3
  MAT-file, which scipy.io.loadmat refuses with NotImplementedError, so an
  example that read it with loadmat would raise there and never reach its
  Lebedev block;
- the five Lebedev grids store their all-zero alphas as uint8, which
  scipy.io.loadmat returns as uint8 unless mat_dtype is set, where MATLAB's
  load returns a double.

The MATLAB values below were printed by R2025b, loading the same grid file, at
17 significant figures.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.examples.fundamentals.quadratures import grid_quality as module

# grid_quality.m: the grid sizes of its two REPULSION loops
REPULSION_SIZES = [100, 200, 400, 800, 1600, 3200, 6400, 12800]

# The sizes of leb_2ang_rank_{5,17,29,41,53}.mat, its Lebedev loop
LEBEDEV_SIZES = [14, 110, 302, 590, 974]

# Each call to grid_test, in the .m's order: grid size, ranks, function family
EXPECTED_CALLS = (
    [(size, list(range(0, 81)), 'Y_lm') for size in REPULSION_SIZES]
    + [(size, list(range(0, 31)), 'D_lmn') for size in REPULSION_SIZES]
    + [(size, list(range(2, 101, 2)), 'Y_lm') for size in LEBEDEV_SIZES]
)

# MATLAB R2025b, load('rep_3ang_12800pts.mat'): alphas(1), alphas(2), alphas(end)
REP_3ANG_12800_ALPHAS_MATLAB = (-2.4100188502898456, 2.9728477832287927, -1.3013081156316992)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with grid_test and spinach_capture recorded."""

    calls: list[dict[str, Any]] = []
    captured: dict[str, Any] = {}

    def recording_grid_test(alphas, betas, gammas, weights, ranks, function_family):
        calls.append(
            {
                'alphas': alphas,
                'betas': betas,
                'gammas': gammas,
                'weights': weights,
                'ranks': np.asarray(ranks),
                'family': function_family,
                'profile': np.full(len(ranks), 1e-3),
            }
        )
        return calls[-1]['profile']

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'grid_test', recording_grid_test)
        patch.setattr(module, 'spinach_capture', captured.update)
        try:
            module.grid_quality()
        finally:
            plt.close('all')

    return calls, captured


def test_every_grid_is_evaluated_in_the_order_of_the_m_file(recorded):
    """Twenty-one calls, the three-angle grids among them up to 12800 points."""

    calls, _ = recorded

    assert [(len(call['weights']), call['ranks'].tolist(), call['family']) for call in calls] == EXPECTED_CALLS


def test_each_grid_reaches_grid_test_whole_and_as_doubles(recorded):
    """Four float64 vectors of one length, and weights that sum to one."""

    calls, _ = recorded

    for call in calls:
        size = len(call['weights'])
        for name in ('alphas', 'betas', 'gammas', 'weights'):
            assert call[name].dtype == np.float64, (size, name)
            assert call[name].shape == (size,), (size, name)
        assert call['weights'].sum() == pytest.approx(1.0, rel=0, abs=1e-12), size


def test_the_lebedev_alphas_are_doubles_and_zero(recorded):
    """The grids store them as uint8; MATLAB's load returns a double column."""

    calls, _ = recorded

    for call in calls[-5:]:
        assert call['alphas'].dtype == np.float64
        assert not np.any(call['alphas'])


def test_the_version_7_3_grid_reaches_grid_test_in_matlab_order(recorded):
    """The sixteenth call is rep_3ang_12800pts.mat, element for element as MATLAB loads it."""

    calls, _ = recorded
    alphas = calls[15]['alphas']

    assert calls[15]['family'] == 'D_lmn'
    assert len(alphas) == 12800
    assert (alphas[0], alphas[1], alphas[-1]) == REP_3ANG_12800_ALPHAS_MATLAB


def test_the_capture_is_the_last_lebedev_evaluation(recorded):
    """MATLAB's capture of this example holds grid_profile and ranks, each 1x50."""

    calls, captured = recorded

    assert set(captured) == {'grid_profile', 'ranks'}
    np.testing.assert_array_equal(captured['ranks'], np.arange(2, 101, 2))
    assert captured['grid_profile'] is calls[-1]['profile']


@pytest.fixture(scope='module')
def plotted_x_values():
    """The x values of every curve of the three figures, one list of arrays per figure."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'grid_test', lambda a, b, g, w, ranks, family: np.full(len(ranks), 1e-3))
        patch.setattr(module, 'spinach_capture', lambda **outputs: None)
        try:
            module.grid_quality()
            return [
                [np.asarray(line.get_xdata()) for line in plt.figure(number).axes[0].lines]
                for number in plt.get_fignums()
            ]
        finally:
            plt.close('all')


class TestThePlottedRanks:
    """MATLAB's plot(grid_profile(2:end)) puts rank 1 at x=1, so each point sits at its rank."""

    def test_the_two_angle_figure_starts_at_rank_one_and_ends_at_eighty(self, plotted_x_values):
        for x_values in plotted_x_values[0]:
            np.testing.assert_array_equal(x_values, np.arange(1, 81))

    def test_the_three_angle_figure_starts_at_rank_one_and_ends_at_thirty(self, plotted_x_values):
        for x_values in plotted_x_values[1]:
            np.testing.assert_array_equal(x_values, np.arange(1, 31))
