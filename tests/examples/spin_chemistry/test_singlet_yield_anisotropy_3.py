"""Tests for examples/spin_chemistry/singlet_yield_anisotropy_3.py.

The example computes the singlet yield of a radical pair at every orientation
of a 32-point Lebedev grid, `powder()` returning one yield per orientation
because `sum_up` is 0, and plots the yields against the grid's beta angles.
The powder average is minutes of work, so here `powder` is a stand-in that
loads the grid the example asks for, as `powder` does, hands it back through
the parameters as Spintropy's `powder` does, and returns a distinct yield for
each orientation. `spinach_capture` is a recorder.

What each check fails on:

- **Each orientation's yield is captured under a name of its own.** MATLAB's
  `powder` returns the yields as a cell array, which the MATLAB capture hook
  refuses, so the container cannot be captured whole on either side. Each
  element is captured instead, `yields_1` to `yields_32`, named by MATLAB's
  1-based index.
- **`yields_n` is the n-th orientation's yield**, MATLAB's `yields{n}`: an
  index taken from the wrong end, or off by one, captures another
  orientation's yield under the name.
- **There is one name for every orientation of the grid**: a grid of fewer
  points would raise at the capture, and one of more would leave yields
  uncaptured.
- **`grid_betas` is the grid's beta angles**, the plot's abscissa.
- **Through the real `powder()`, `yields_n` is the n-th orientation's
  answer.** A pulse sequence that returns the beta angle it was run at, put
  through the real `powder()` on the real grid, makes `yields_n` equal the
  n-th entry of `grid_betas`, whose 32 values are distinct, so any other
  index reads as another angle.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

import spintropy
import spintropy.examples.spin_chemistry.singlet_yield_anisotropy_3 as module
from spintropy import powder, rydmr

# Where Spintropy keeps its spherical grids, which powder() loads by name
GRIDS = Path(spintropy.__file__).resolve().parent / 'kernel' / 'grids'

# The grid the example averages over, and its number of orientations
GRID_NAME = 'leb_1ang_rank_63'
ORIENTATIONS = 32


def stand_in_yield(orientation):
    """The singlet yield the stand-in returns at one orientation, 0-based: distinct at every orientation."""
    return 0.25 + orientation / 1000


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with powder() replaced and the capture recorded."""

    calls: list[dict] = []
    captures: list[dict] = []

    def stand_in_powder(spin_system, pulse_sequence, parameters, assumptions):
        grid = loadmat(str(GRIDS / f'{parameters["grid"]}.mat'))
        yields = [stand_in_yield(orientation) for orientation in range(grid['weights'].size)]
        calls.append(
            {
                'sequence': pulse_sequence,
                'grid': parameters['grid'],
                'sum_up': parameters['sum_up'],
                'assumptions': assumptions,
                'sph_grid': grid,
                'yields': yields,
            }
        )
        parameters['sph_grid'] = grid
        return yields

    def recording_capture(**outputs):
        captures.append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'powder', stand_in_powder)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.singlet_yield_anisotropy_3()
        finally:
            plt.close('all')
    return calls, captures


class TestWhatIsCaptured:
    """The beta angles, and the yield at each orientation under a name of its own."""

    def test_the_capture_is_made_once(self, recorded):
        _, captures = recorded
        assert len(captures) == 1

    def test_the_names_are_the_beta_angles_and_one_per_orientation(self, recorded):
        _, captures = recorded
        expected = {'grid_betas'} | {f'yields_{n}' for n in range(1, ORIENTATIONS + 1)}
        assert set(captures[0]) == expected

    def test_the_cell_array_is_not_captured_whole(self, recorded):
        _, captures = recorded
        assert 'yields' not in captures[0]

    def test_yields_n_is_the_nth_orientations_yield(self, recorded):
        calls, captures = recorded
        for n in range(1, ORIENTATIONS + 1):
            assert captures[0][f'yields_{n}'] == calls[0]['yields'][n - 1]

    def test_every_captured_yield_is_one_number(self, recorded):
        _, captures = recorded
        for n in range(1, ORIENTATIONS + 1):
            value = np.asarray(captures[0][f'yields_{n}'])
            assert value.ndim == 0
            assert np.issubdtype(value.dtype, np.floating)

    def test_grid_betas_is_the_grids_beta_angles(self, recorded):
        calls, captures = recorded
        assert np.array_equal(captures[0]['grid_betas'], calls[0]['sph_grid']['betas'])


class TestThePowderCall:
    """The example asks for the per-orientation yields on the 32-point grid."""

    def test_powder_is_called_once_for_the_singlet_yield(self, recorded):
        calls, _ = recorded
        assert len(calls) == 1
        assert calls[0]['sequence'] is rydmr
        assert calls[0]['assumptions'] == 'labframe'

    def test_the_yields_come_back_one_per_orientation(self, recorded):
        calls, _ = recorded
        assert calls[0]['sum_up'] == 0

    def test_the_grid_has_one_orientation_per_captured_yield(self, recorded):
        calls, _ = recorded
        assert calls[0]['grid'] == GRID_NAME
        assert calls[0]['sph_grid']['weights'].size == ORIENTATIONS


def beta_sequence(spin_system, parameters, H, R, K):
    """A pulse sequence that answers with the beta angle of the orientation it is run at."""
    return float(parameters['current_angles'][1])


@pytest.fixture(scope='module')
def real_powder_capture():
    """Run the example through the real powder(), serially, with the beta-reporting sequence in place of rydmr."""

    captures: list[dict] = []

    def serial_powder(spin_system, pulse_sequence, parameters, assumptions):
        parameters['serial'] = True
        return powder(spin_system, beta_sequence, parameters, assumptions)

    def recording_capture(**outputs):
        captures.append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'powder', serial_powder)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.singlet_yield_anisotropy_3()
        finally:
            plt.close('all')
    return captures[0]


class TestThroughTheRealPowder:
    """The real powder() hands back one answer per orientation in the grid's order, and the capture keeps it."""

    def test_the_grids_beta_angles_are_all_distinct(self, real_powder_capture):
        betas = np.asarray(real_powder_capture['grid_betas']).ravel()
        assert betas.size == ORIENTATIONS
        assert np.unique(betas).size == ORIENTATIONS

    def test_yields_n_is_the_answer_at_the_nth_beta_angle(self, real_powder_capture):
        betas = np.asarray(real_powder_capture['grid_betas']).ravel()
        for n in range(1, ORIENTATIONS + 1):
            assert real_powder_capture[f'yields_{n}'] == betas[n - 1], n

    def test_every_yield_is_a_number_the_matlab_hook_accepts(self, real_powder_capture):
        for n in range(1, ORIENTATIONS + 1):
            value = real_powder_capture[f'yields_{n}']
            assert not isinstance(value, (list, tuple, dict, str)), n
            assert np.issubdtype(np.asarray(value).dtype, np.number), n
