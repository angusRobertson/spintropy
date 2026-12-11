"""Tests for examples/optimal_control/case_studies/Skinner_JMR_2011/toroid_offset_column.py.

The module is the loop body of the offset loop in toroid_response_map, kept in
a file of its own so that parfor() can send it to a worker by name. The body
runs here on the real one-proton spin system the example builds, with the
paper's rectangular pulse, 25 kHz about y at the outer radius for 3.74
microseconds, because a rectangular pulse has a closed form that does not come
from the port: at a radius where the field is w1 and at an offset W, the x
magnetisation after a time t is (w1/w_eff)*sin(w_eff*t) with
w_eff = hypot(w1, W).

What each check fails on:

- **The RF field at a radius is 2*pi times the waveform in Hz times that
  radius' scale.** A body that left out the 2*pi, or the scale, or applied the
  scale of another radius, gives another number.
- **One element for each radius, in the order of radii_m**, and **the item
  selects the offset**.
- **The first waveform row drives Lx and the second Ly.**
- **A several-slice waveform is read column by column.**
- **The body and its broadcast pickle**, which is why the file exists.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.sparse.linalg import norm as spnorm

from spintropy import assume, basis, create, hamiltonian, operator, state
from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011.toroid_offset_column import (
    toroid_offset_column,
)

# The paper's hard pulse at the outer radius, in Hz, and its duration
HARD_HZ = np.array([[0.0], [25e3]])
HARD_DT = np.array([3.74e-6])

# Radii in metres, not evenly spaced, and offsets in Hz, not symmetric
RADII_M = np.array([1e-3, 2.5e-3, 6e-3])
RF_SCALE = 6e-3 / RADII_M
OFFSET_HZ = np.array([0.0, 1.5e3, -40e3])


@pytest.fixture(scope='module')
def system():
    """The spin system, states and operators that toroid_response_map builds."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = basis(create(sys, inter), bas)
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)
    rho_x = state(spin_system, 'Lx', 0)
    rho_x = rho_x / spnorm(rho_x)
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    return {
        'spin_system': spin_system,
        'H': H,
        'lx': operator(spin_system, 'Lx', 0),
        'ly': operator(spin_system, 'Ly', 0),
        'lz': operator(spin_system, 'Lz', 0),
        'rho_z': rho_z,
        'rho_x': rho_x,
    }


def run_body(system, n_offset, rf_hz, pulse_dt, rf_scale=RF_SCALE):
    """One call of the body with the module's grids."""
    return toroid_offset_column(
        n_offset,
        system['H'],
        OFFSET_HZ,
        system['lz'],
        RADII_M,
        rf_scale,
        rf_hz,
        system['spin_system'],
        system['lx'],
        system['ly'],
        pulse_dt,
        system['rho_z'],
        system['rho_x'],
    )


def closed_form(offset_hz, duration=HARD_DT[0]):
    """The x magnetisation after the y pulse at one offset, for every radius."""
    w1 = 2 * np.pi * 25e3 * RF_SCALE
    offset = 2 * np.pi * offset_hz
    w_eff = np.hypot(w1, offset)
    return (w1 / w_eff) * np.sin(w_eff * duration)


@pytest.mark.parametrize('n_offset', [0, 1, 2])
def test_the_hard_pulse_gives_the_closed_form_at_every_radius(system, n_offset):
    """The body's column against the rotation formula, at every offset."""
    column = run_body(system, n_offset, HARD_HZ, HARD_DT)
    np.testing.assert_allclose(column, closed_form(OFFSET_HZ[n_offset]), rtol=0, atol=1e-10)


def test_on_resonance_the_flip_angle_follows_the_inverse_radius(system):
    """sin(2*pi*25e3*3.74e-6*6e-3/r): 0.587 rad at the wall, six times that at 1 mm."""
    column = run_body(system, 0, HARD_HZ, HARD_DT)
    np.testing.assert_allclose(column, np.sin(2 * np.pi * 25e3 * 3.74e-6 * 6e-3 / RADII_M), rtol=0, atol=1e-10)


def test_each_radius_takes_its_own_scale(system):
    """Scales in another order give the column in that order."""
    reversed_column = run_body(system, 0, HARD_HZ, HARD_DT, rf_scale=RF_SCALE[::-1])
    np.testing.assert_allclose(reversed_column, run_body(system, 0, HARD_HZ, HARD_DT)[::-1], rtol=0, atol=1e-12)


def test_the_first_waveform_row_drives_lx_and_the_second_ly(system):
    """A pulse about x leaves no x magnetisation on resonance."""
    about_x = run_body(system, 0, HARD_HZ[::-1], HARD_DT)
    np.testing.assert_allclose(about_x, 0.0, rtol=0, atol=1e-10)


def test_a_waveform_of_several_slices_is_read_column_by_column(system):
    """Two half-length slices of the same field are the one-slice pulse; a second slice of zero field is half of it."""
    one_slice = run_body(system, 0, HARD_HZ, HARD_DT)
    two_slices = run_body(system, 0, np.hstack([HARD_HZ, HARD_HZ]), np.array([HARD_DT[0] / 2, HARD_DT[0] / 2]))
    np.testing.assert_allclose(two_slices, one_slice, rtol=0, atol=1e-10)

    # The second column is zero, so only the first half of the pulse acts
    half_then_nothing = run_body(
        system, 0, np.hstack([HARD_HZ, np.zeros((2, 1))]), np.array([HARD_DT[0] / 2, HARD_DT[0] / 2])
    )
    np.testing.assert_allclose(
        half_then_nothing, np.sin(2 * np.pi * 25e3 * (HARD_DT[0] / 2) * RF_SCALE), rtol=0, atol=1e-10
    )


def test_the_column_has_one_real_element_for_each_radius(system):
    """A one-dimensional real column that the call site can assign into mag_x[:, n_offset]."""
    column = run_body(system, 1, HARD_HZ, HARD_DT)
    assert isinstance(column, np.ndarray)
    assert column.shape == (RADII_M.size,)
    assert column.dtype == np.float64
    assert len(set(np.round(column, 9))) == RADII_M.size


def test_the_body_pickles_by_name():
    """parfor() sends the body to a worker by its qualified name."""
    assert pickle.loads(pickle.dumps(toroid_offset_column)) is toroid_offset_column
    assert toroid_offset_column.__module__.endswith('Skinner_JMR_2011.toroid_offset_column')


def test_the_broadcast_the_example_builds_pickles(system):
    """Every broadcast element crosses to a worker."""
    broadcast = (
        system['H'],
        OFFSET_HZ,
        system['lz'],
        RADII_M,
        RF_SCALE,
        HARD_HZ,
        system['spin_system'],
        system['lx'],
        system['ly'],
        HARD_DT,
        system['rho_z'],
        system['rho_x'],
    )
    restored = pickle.loads(pickle.dumps(broadcast))
    assert len(restored) == len(broadcast)
    np.testing.assert_array_equal(restored[4], RF_SCALE)
    np.testing.assert_array_equal(restored[5], HARD_HZ)
