"""Tests for examples/shaped_pulses/shaped_pulse_oia_point.py.

The module is the loop body of the parfor over offsets in shaped_pulse_oia, kept in a
file of its own so that parfor() can send it to a worker by name. The body runs here on
the real one-proton spin system the example builds, with a one-slice rectangular pulse
in place of the adiabatic waveform, because a rectangular pulse has a closed form that
does not come from the port: a field w1 about x for a time t at an offset W turns the
magnetisation by beta = hypot(w1, W)*t about the axis (w1, 0, W)/hypot(w1, W), which
leaves (W**2 + w1**2*cos(beta))/(w1**2 + W**2) of Lz.

What each check fails on:

- **The value is the Lz projection after the pulse.** On resonance it is cos(w1*t), and
  off resonance the closed form above; a body that projected on another state, dropped
  the offset or scaled it without the 2*pi gives another number.
- **The item selects the offset.** Three offsets, three different answers.
- **The value is a real scalar**, which the call site stores into a float array.
- **The body pickles by name**, which is why the file exists.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.sparse.linalg import norm as spnorm

from spintropy import basis, create, operator, state
from spintropy.examples.shaped_pulses.shaped_pulse_oia_point import shaped_pulse_oia_point

# A rectangular pulse: 10 kHz for 20 microseconds is a 72 degree turn on resonance
W1 = 2 * np.pi * 10e3
SLICE = 20e-6

# Offsets in Hz, not symmetric, so that an index slip moves the answer
OFFSETS = np.array([0.0, 7e3, -12e3])


@pytest.fixture(scope='module')
def system():
    """The one-proton spin system, operators and normalised state that the example builds."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = basis(create(sys, inter), bas)
    rho0 = state(spin_system, 'Lz', '1H')
    rho0 = rho0 / spnorm(rho0)
    return {
        'spin_system': spin_system,
        'Lx': operator(spin_system, 'Lx', '1H'),
        'Ly': operator(spin_system, 'Ly', '1H'),
        'Lz': operator(spin_system, 'Lz', '1H'),
        'rho0': rho0,
    }


def run_body(system, k, Cx, Cy):
    """One call of the body with a one-slice pulse."""
    return shaped_pulse_oia_point(
        k,
        system['spin_system'],
        OFFSETS,
        system['Lz'],
        system['Lx'],
        system['Ly'],
        np.array([Cx]),
        np.array([Cy]),
        np.array([SLICE]),
        system['rho0'],
    )


@pytest.mark.parametrize('k', range(OFFSETS.size))
def test_the_value_is_the_lz_left_after_a_turn_about_the_effective_field(system, k):
    """(W**2 + w1**2*cos(beta))/w_eff**2 with beta = w_eff*t."""
    offset = 2 * np.pi * OFFSETS[k]
    w_eff = np.hypot(W1, offset)
    expected = (offset**2 + W1**2 * np.cos(w_eff * SLICE)) / w_eff**2

    assert run_body(system, k, W1, 0.0) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_the_item_selects_the_offset(system):
    """Three offsets give three different values."""
    values = [run_body(system, k, W1, 0.0) for k in range(OFFSETS.size)]

    assert len(set(np.round(values, 9))) == OFFSETS.size


def test_a_pulse_about_y_leaves_the_same_lz(system):
    """The Lz left does not depend on the phase of the pulse."""
    assert run_body(system, 1, 0.0, W1) == pytest.approx(run_body(system, 1, W1, 0.0), rel=1e-9, abs=1e-12)


def test_the_value_is_a_real_scalar(system):
    """The call site stores it into a float array."""
    value = run_body(system, 0, W1, 0.0)

    assert np.ndim(value) == 0
    assert np.isrealobj(value)


def test_the_body_pickles_by_name():
    """parfor() sends the body to its workers by name."""
    assert pickle.loads(pickle.dumps(shaped_pulse_oia_point)) is shaped_pulse_oia_point
