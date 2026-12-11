"""Tests for examples/optimal_control/case_studies/Kobzar_JMR_2004/bebop_bibop_offset_row.py.

The module is the loop body of the offset loop in bebop_bibop_profiles, kept
in a file of its own so that parfor() can send it to a worker by name. The
body runs here on the real one-proton spin system the example builds, with a
one-slice rectangular pulse in place of the deposited waveform, because a
rectangular pulse has a closed form that does not come from the port: a field
w1 about y for a time t at an offset W turns the magnetisation by
beta = hypot(w1, W)*t about the unit axis (0, w1, W)/hypot(w1, W), which takes
Lz to an x component of (w1/w_eff)*sin(beta) and a z component of
cos(beta) + (W/w_eff)^2*(1 - cos(beta)).

What each check fails on:

- **The excitation score is the x component, the inversion score minus the z
  component.** A body that scored against the wrong target, or dropped the
  target's sign, gives another number.
- **One element for each RF scale, in the order of rf_scales.** The scales are
  not symmetric about one, so a reversed or sorted row differs.
- **The item selects the offset.** Two offsets with different answers.
- **The x row of the waveform drives Lx and the y row Ly.** A pulse about x
  leaves no x magnetisation; one about y leaves sin(beta).
- **The body and its broadcast pickle**, which is why the file exists.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.sparse.linalg import norm as spnorm

from spintropy import assume, basis, create, hamiltonian, operator, state
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2004.bebop_bibop_offset_row import (
    bebop_bibop_offset_row,
)

# A rectangular pulse: 10 kHz for 25 microseconds is a quarter turn at the nominal RF scale
RF_RAD = 2 * np.pi * 10e3
PULSE_DT = np.array([25e-6])

# Offsets in Hz and RF scales, neither symmetric, so that an index slip moves the answer
OFFSET_HZ = np.array([0.0, 4e3, -7e3])
RF_SCALES = np.array([0.5, 1.0, 1.3])


@pytest.fixture(scope='module')
def system():
    """The spin system, states and operators that bebop_bibop_profiles builds."""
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
        'targets': [rho_x, -rho_z],
    }


def dense(matrix):
    """A matrix as a numpy array, whether it came sparse or not."""
    return matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)


def run_body(system, n_offset, xy_rad, pulse_index):
    """One call of the body with the module's grids."""
    return bebop_bibop_offset_row(
        n_offset,
        system['H'],
        OFFSET_HZ,
        system['lz'],
        RF_SCALES,
        xy_rad,
        system['spin_system'],
        system['lx'],
        system['ly'],
        PULSE_DT,
        system['rho_z'],
        system['targets'],
        pulse_index,
    )


def closed_form(offset_hz):
    """The x and z components after the y pulse at one offset, for every RF scale."""
    w1 = RF_SCALES * RF_RAD
    offset = 2 * np.pi * offset_hz
    w_eff = np.hypot(w1, offset)
    beta = w_eff * PULSE_DT[0]
    return (w1 / w_eff) * np.sin(beta), np.cos(beta) + (offset / w_eff) ** 2 * (1 - np.cos(beta))


Y_PULSE = np.array([[0.0], [RF_RAD]])
X_PULSE = np.array([[RF_RAD], [0.0]])


@pytest.mark.parametrize('n_offset', [0, 1, 2])
def test_the_excitation_score_is_the_x_magnetisation(system, n_offset):
    """Target 0 is Lx: the score is the x component the closed form gives."""
    x_component, _ = closed_form(OFFSET_HZ[n_offset])
    row = run_body(system, n_offset, Y_PULSE, 0)
    np.testing.assert_allclose(row, x_component, rtol=0, atol=1e-10)


@pytest.mark.parametrize('n_offset', [0, 1, 2])
def test_the_inversion_score_is_minus_the_z_magnetisation(system, n_offset):
    """Target 1 is -Lz: the score is minus the z component the closed form gives."""
    _, z_component = closed_form(OFFSET_HZ[n_offset])
    row = run_body(system, n_offset, Y_PULSE, 1)
    np.testing.assert_allclose(row, -z_component, rtol=0, atol=1e-10)


def test_on_resonance_the_quarter_turn_scores_the_sine_of_the_scaled_angle(system):
    """The simplest case, written out: sin(scale*pi/2) for excitation, -cos(scale*pi/2) for inversion."""
    np.testing.assert_allclose(run_body(system, 0, Y_PULSE, 0), np.sin(RF_SCALES * np.pi / 2), rtol=0, atol=1e-10)
    np.testing.assert_allclose(run_body(system, 0, Y_PULSE, 1), -np.cos(RF_SCALES * np.pi / 2), rtol=0, atol=1e-10)


def test_the_first_waveform_row_drives_lx_and_the_second_ly(system):
    """A pulse about x leaves no x magnetisation on resonance; the same amplitude about y does."""
    about_x = run_body(system, 0, X_PULSE, 0)
    about_y = run_body(system, 0, Y_PULSE, 0)
    np.testing.assert_allclose(about_x, 0.0, rtol=0, atol=1e-10)
    assert np.all(about_y > 0.5)


def test_the_row_has_one_real_element_for_each_rf_scale(system):
    """A one-dimensional real row that the call site can assign into fidelity[n_offset, :]."""
    row = run_body(system, 1, Y_PULSE, 0)
    assert isinstance(row, np.ndarray)
    assert row.shape == (RF_SCALES.size,)
    assert row.dtype == np.float64

    # Three different scales give three different numbers, so the order is observable
    assert len(set(np.round(row, 9))) == RF_SCALES.size


def test_the_broadcast_is_not_modified(system):
    """The body reads its arguments and writes none of them."""
    waveform = Y_PULSE.copy()
    offsets_before, scales_before, drift_before = OFFSET_HZ.copy(), RF_SCALES.copy(), dense(system['H']).copy()
    run_body(system, 2, waveform, 0)
    np.testing.assert_array_equal(waveform, Y_PULSE)
    np.testing.assert_array_equal(OFFSET_HZ, offsets_before)
    np.testing.assert_array_equal(RF_SCALES, scales_before)
    np.testing.assert_array_equal(dense(system['H']), drift_before)


def test_the_body_pickles_by_name():
    """parfor() sends the body to a worker by its qualified name."""
    assert pickle.loads(pickle.dumps(bebop_bibop_offset_row)) is bebop_bibop_offset_row
    assert bebop_bibop_offset_row.__module__.endswith('Kobzar_JMR_2004.bebop_bibop_offset_row')


def test_the_broadcast_the_example_builds_pickles(system):
    """Every broadcast element crosses to a worker, the spin system included."""
    broadcast = (
        system['H'],
        OFFSET_HZ,
        system['lz'],
        RF_SCALES,
        Y_PULSE,
        system['spin_system'],
        system['lx'],
        system['ly'],
        PULSE_DT,
        system['rho_z'],
        system['targets'],
        0,
    )
    restored = pickle.loads(pickle.dumps(broadcast))
    assert len(restored) == len(broadcast)
    np.testing.assert_array_equal(restored[1], OFFSET_HZ)
    np.testing.assert_array_equal(dense(restored[9]), dense(system['rho_z']))
