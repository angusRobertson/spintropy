"""Tests for examples/nmr_spen/conv_test.py.

The example simulates a pulsed field gradient spin echo on 50 grid sizes and
three finite difference stencils, at twenty gradient amplitudes each, and
fits the Stejskal-Tanner equation to each attenuation curve to get the
diffusion coefficient back. The simulations take an hour on one core, so here
the parfor over the gradient amplitudes is a stand-in that returns an exact
Stejskal-Tanner curve, scaled by an amplitude the normalisation has to
remove, for a diffusion coefficient that depends on the grid size and the
stencil size of the call. `spinach_capture` is a recorder.

What each check fails on:

- **Five quantities are captured, and no container, timing or loop index.**
  The normalised intensities are a 50x3 cell array of rows in MATLAB, which
  the MATLAB capture hook refuses, so they cannot be compared; the fitted
  coefficients carry their result. The wall clock times measure the host,
  and the two loop variables end one apart in the two languages.
- **Each fitted coefficient is its own grid size's and stencil size's**: the
  fit recovers the stand-in's coefficient, so a value in the wrong cell, a
  missing normalisation or a fit to the wrong points reads as a different
  number.
- **The ideal curve is the Stejskal-Tanner curve at 18e-10 m^2/s**, the
  coefficient the example simulates.
- **No captured value is a container of arrays.** A nested list of
  intensity rows converts to a numeric array in NumPy, so the numeric check
  alone passes it, but it is MATLAB's cell array, which the MATLAB capture
  hook refuses; every captured value must be an array or a flat list of
  numbers.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_spen.conv_test as module
from spintropy import spin, st_ideal
from spintropy.examples.nmr_spen.gradient_amp_intensity import gradient_amp_intensity

# The names the example captures, as the MATLAB side captures them
CAPTURED_NAMES = {'grid_sizes', 'D', 'grad_amps', 'ideal_curve', 'stencil_sizes'}

# The example's lists, as conv_test.m writes them
GRID_SIZES = [math.ceil(value) for value in np.linspace(1000, 10000, 50)]
STENCIL_SIZES = [3, 5, 7]
GRAD_AMPS = np.linspace(0, 0.5, 20)

# The amplitude the stand-in's intensities carry, which the normalisation removes
AMPLITUDE = 7.5


def stand_in_coefficient(grid_size, stencil_size):
    """The diffusion coefficient the stand-in simulates for one grid and stencil, in units of 1e-10 m^2/s."""
    return grid_size / 1000 + stencil_size / 10


def stejskal_tanner(grad_amps, parameters, coefficient):
    """The attenuation exp(-(g*gamma*delta)^2*(Delta-delta/3)*D) at each gradient amplitude, D in m^2/s."""
    gamma = spin(parameters['spins'][0])[1]
    delta_sml, delta_big = parameters['delta_sml'], parameters['delta_big']
    return np.exp(-((grad_amps * gamma * delta_sml) ** 2) * (delta_big - delta_sml / 3) * coefficient)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with the gradient amplitude parfor replaced and the capture recorded."""

    calls: list[dict] = []
    captures: list[dict] = []

    def stand_in_parfor(body, items, broadcast):
        parameters, grad_amps = broadcast[0], broadcast[1]
        calls.append(
            {
                'body': body,
                'items': list(items),
                'npts': int(parameters['npts']),
                'stencil': parameters['deriv'][1],
                'sequence': broadcast[3],
            }
        )
        coefficient = stand_in_coefficient(parameters['npts'], parameters['deriv'][1]) * 1e-10
        return list(AMPLITUDE * stejskal_tanner(grad_amps, parameters, coefficient))

    def recording_capture(**outputs):
        captures.append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'parfor', stand_in_parfor)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.conv_test()
        finally:
            plt.close('all')
    return calls, captures


class TestWhatIsCaptured:
    """The example declares five quantities as its result."""

    def test_the_capture_is_made_once(self, recorded):
        _, captures = recorded
        assert len(captures) == 1

    def test_exactly_the_five_names_are_captured(self, recorded):
        _, captures = recorded
        assert set(captures[0]) == CAPTURED_NAMES

    def test_no_cell_array_timing_or_loop_index_is_captured(self, recorded):
        _, captures = recorded
        assert not {'sig_ints', 'T', 'k', 's'} & set(captures[0])

    def test_every_captured_value_is_one_numeric_array(self, recorded):
        _, captures = recorded
        for name, value in captures[0].items():
            assert np.issubdtype(np.asarray(value).dtype, np.number), name

    def test_the_axes_are_the_examples_lists(self, recorded):
        _, captures = recorded
        assert np.array_equal(captures[0]['grid_sizes'], GRID_SIZES)
        assert np.array_equal(captures[0]['stencil_sizes'], STENCIL_SIZES)
        assert np.array_equal(captures[0]['grad_amps'], GRAD_AMPS)

    def test_each_fitted_coefficient_is_its_own_grid_and_stencils(self, recorded):
        _, captures = recorded
        expected = np.array([[stand_in_coefficient(grid, stencil) for stencil in STENCIL_SIZES] for grid in GRID_SIZES])
        assert np.shape(captures[0]['D']) == (len(GRID_SIZES), len(STENCIL_SIZES))
        np.testing.assert_allclose(captures[0]['D'], expected, rtol=1e-10, atol=0)

    def test_the_ideal_curve_is_the_stejskal_tanner_curve_at_the_simulated_coefficient(self, recorded):
        _, captures = recorded
        parameters = {'spins': ['1H'], 'delta_sml': 0.002, 'delta_big': 0.050}
        expected = stejskal_tanner(GRAD_AMPS, parameters, 18e-10)
        np.testing.assert_allclose(captures[0]['ideal_curve'], expected, rtol=1e-12, atol=0)


class TestWhatTheLoopsDo:
    """Every grid size meets every stencil size, in the order of the two lists."""

    def test_one_parfor_per_grid_and_stencil_in_order(self, recorded):
        calls, _ = recorded
        expected = [(grid, stencil) for grid in GRID_SIZES for stencil in STENCIL_SIZES]
        assert [(call['npts'], call['stencil']) for call in calls] == expected

    def test_each_parfor_runs_the_shared_body_over_every_gradient_amplitude(self, recorded):
        calls, _ = recorded
        for call in calls:
            assert call['body'] is gradient_amp_intensity
            assert call['items'] == list(range(len(GRAD_AMPS)))
            assert call['sequence'] is st_ideal


def holds_a_container(value):
    """True when a captured value is a list, tuple or dict that holds a list, tuple, dict or array: a cell in MATLAB."""
    if isinstance(value, dict):
        return True
    if isinstance(value, (list, tuple)):
        return any(isinstance(element, (list, tuple, dict, np.ndarray)) for element in value)
    return False


class TestWhatTheMatlabHookAccepts:
    """Every captured value is one array or a flat list of numbers, which MATLAB holds as a numeric array."""

    def test_no_captured_value_is_a_container_of_arrays(self, recorded):
        _, captures = recorded
        for name, value in captures[0].items():
            assert not holds_a_container(value), name

    def test_no_captured_array_holds_objects(self, recorded):
        _, captures = recorded
        for name, value in captures[0].items():
            assert np.asarray(value).dtype != object, name
