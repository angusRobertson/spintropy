"""Tests for examples/optimal_control/case_studies/Kobzar_JMR_2012/ur180_offset_row.py.

The module is the loop body of the offset loop in ur180_profiles, kept in a
file of its own so that parfor() can send it to a worker by name. The body
runs here on the real one-proton spin system the example builds, with a
one-slice rectangular pulse in place of the deposited waveform, because a
rectangular pulse has a closed form that does not come from the port. A field
w1 about y for a time t at an offset W is a rotation R by
beta = hypot(w1, W)*t about the unit axis n = (0, w1, W)/hypot(w1, W), and the
score against the pi rotation about y, diag(-1, 1, -1), is

    (-R_xx + R_yy - R_zz)/3 = (-cos(beta) + (1 - cos(beta))*(n_y^2 - n_z^2))/3

which holds for either sense of rotation, since R_ii = cos(beta) +
n_i^2*(1 - cos(beta)).

What each check fails on:

- **The score is the mean of the three state overlaps with the three targets.**
  A body that scored one state, forgot the division by three, or paired the
  states with the wrong targets gives another number.
- **A half turn about y on resonance scores one, and no pulse minus a third.**
- **One element for each RF scale, in the order of rf_scales**, and **the item
  selects the offset**.
- **The body and its broadcast pickle**, which is why the file exists.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm

from spintropy import assume, basis, create, hamiltonian, operator, state
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2012.ur180_offset_row import ur180_offset_row

# A rectangular pulse: 10 kHz for 50 microseconds is a half turn at the nominal RF scale
RF_RAD = 2 * np.pi * 10e3
PULSE_DT = np.array([50e-6])

# Offsets in Hz and RF scales, neither symmetric, so that an index slip moves the answer
OFFSET_HZ = np.array([0.0, 3e3, -6e3])
RF_SCALES = np.array([0.6, 1.0, 1.3])

Y_PULSE = np.array([[0.0], [RF_RAD]])
NO_PULSE = np.array([[0.0], [0.0]])


@pytest.fixture(scope='module')
def system():
    """The spin system, states and operators that ur180_profiles builds."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = basis(create(sys, inter), bas)
    states = []
    for name in ('Lx', 'Ly', 'Lz'):
        rho = state(spin_system, name, 0)
        states.append(rho / spnorm(rho))
    rho_x, rho_y, rho_z = states
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    return {
        'spin_system': spin_system,
        'H': H,
        'lx': operator(spin_system, 'Lx', 0),
        'ly': operator(spin_system, 'Ly', 0),
        'lz': operator(spin_system, 'Lz', 0),
        'initial': sps.hstack([rho_x, rho_y, rho_z], format='csc'),
        'target': sps.hstack([-rho_x, rho_y, -rho_z], format='csc'),
        'states': states,
    }


def run_body(system, n_offset, xy_rad, initial=None, target=None):
    """One call of the body with the module's grids."""
    return ur180_offset_row(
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
        system['initial'] if initial is None else initial,
        system['target'] if target is None else target,
    )


def closed_form(offset_hz):
    """The three-state score of the y pulse at one offset, for every RF scale."""
    w1 = RF_SCALES * RF_RAD
    offset = 2 * np.pi * offset_hz
    w_eff = np.hypot(w1, offset)
    beta = w_eff * PULSE_DT[0]
    return (-np.cos(beta) + (1 - np.cos(beta)) * ((w1 / w_eff) ** 2 - (offset / w_eff) ** 2)) / 3


@pytest.mark.parametrize('n_offset', [0, 1, 2])
def test_the_score_is_the_closed_form_of_a_rotation_against_a_half_turn_about_y(system, n_offset):
    """The body's row against the rotation-matrix formula, at every offset."""
    row = run_body(system, n_offset, Y_PULSE)
    np.testing.assert_allclose(row, closed_form(OFFSET_HZ[n_offset]), rtol=0, atol=1e-10)


def test_a_half_turn_about_y_on_resonance_scores_one(system):
    """At the nominal scale the rectangular pulse is the target rotation itself."""
    row = run_body(system, 0, Y_PULSE)
    assert row[1] == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(row, (1 - 2 * np.cos(RF_SCALES * np.pi)) / 3, rtol=0, atol=1e-10)


def test_no_pulse_scores_minus_a_third(system):
    """The identity against diag(-1, 1, -1): (-1 + 1 - 1)/3."""
    row = run_body(system, 0, NO_PULSE)
    np.testing.assert_allclose(row, -1 / 3, rtol=0, atol=1e-12)


def test_the_states_are_paired_with_their_targets_column_by_column(system):
    """A target with the first two columns exchanged scores differently: the trace pairs column k with column k."""
    rho_x, rho_y, rho_z = system['states']
    exchanged = sps.hstack([rho_y, -rho_x, -rho_z], format='csc')
    row = run_body(system, 0, Y_PULSE, target=exchanged)

    # Under a half turn about y, Lx goes to -Lx and Ly stays, so both exchanged overlaps vanish and Lz alone scores
    assert row[1] == pytest.approx(1 / 3, abs=1e-10)


def test_the_row_has_one_real_element_for_each_rf_scale(system):
    """A one-dimensional real row that the call site can assign into fidelity[n_offset, :]."""
    row = run_body(system, 1, Y_PULSE)
    assert isinstance(row, np.ndarray)
    assert row.shape == (RF_SCALES.size,)
    assert row.dtype == np.float64
    assert len(set(np.round(row, 9))) == RF_SCALES.size


def test_the_body_pickles_by_name():
    """parfor() sends the body to a worker by its qualified name."""
    assert pickle.loads(pickle.dumps(ur180_offset_row)) is ur180_offset_row
    assert ur180_offset_row.__module__.endswith('Kobzar_JMR_2012.ur180_offset_row')


def test_the_broadcast_the_example_builds_pickles(system):
    """Every broadcast element crosses to a worker, the three-column states included."""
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
        system['initial'],
        system['target'],
    )
    restored = pickle.loads(pickle.dumps(broadcast))
    assert len(restored) == len(broadcast)
    np.testing.assert_array_equal(restored[9].toarray(), system['initial'].toarray())
    np.testing.assert_array_equal(restored[10].toarray(), system['target'].toarray())
