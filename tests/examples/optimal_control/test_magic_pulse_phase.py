"""Tests for examples/optimal_control/magic_pulse_phase.py: the optimiser's starting point.

The .m draws `guess=(pi/5)*randn(1,60)`. The example draws the same law from a local
generator with a fixed seed, so that a run can be repeated and no other random state
in the process moves. Its stream is not MATLAB's, so the optimised pulse cannot be
compared with MATLAB's; what can be pinned is the guess itself.

A spy stands in for `fmaxnewton`, captures the guess and stops the run, so the housekeeping
before the optimisation is real and the optimisation itself is never entered.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import grape_phase
from spintropy.examples.optimal_control import magic_pulse_phase as module
from spintropy.examples.optimal_control.magic_pulse_phase import magic_pulse_phase


class StopBeforeTheOptimisation(Exception):
    """Raised by the spy, so that the example goes no further than its optimiser call."""


@pytest.fixture
def captured_calls(monkeypatch):
    """Every (cost_function, guess) the example hands to its optimiser."""

    calls = []

    def fmaxnewton_spy(spin_system, cost_function, guess):
        calls.append((cost_function, guess))
        raise StopBeforeTheOptimisation

    monkeypatch.setattr(module, 'fmaxnewton', fmaxnewton_spy)
    return calls


def run_up_to_the_optimiser():
    """Runs the example up to the point where the spy stops it."""

    with pytest.raises(StopBeforeTheOptimisation):
        magic_pulse_phase()


def test_the_guess_is_a_repeatable_draw_of_sixty_normal_phases(captured_calls):
    """Two runs start from the same 60 values, spread as (pi/5)*randn, not a constant."""

    run_up_to_the_optimiser()
    run_up_to_the_optimiser()
    (first_cost, first_guess), (_, second_guess) = captured_calls

    # The example optimises the phase cost function, as the .m does
    assert first_cost is grape_phase

    # The seed makes the draw repeatable, value for value
    assert np.array_equal(first_guess, second_guess)

    # Sixty real phases, every one different, which no constant guess is
    assert first_guess.shape == (60,)
    assert np.isrealobj(first_guess)
    assert np.unique(first_guess).size == 60

    # Standard normal draws scaled by pi/5: the sample's spread and centre, each well inside 3 standard errors
    assert abs(np.std(first_guess, ddof=1) / (np.pi / 5) - 1) < 3 / np.sqrt(2 * 60)
    assert abs(np.mean(first_guess)) < 3 * (np.pi / 5) / np.sqrt(60)


def test_the_draw_comes_from_a_local_generator(captured_calls, monkeypatch):
    """numpy's global random state does not move between the steps either side of the draw."""

    states = {}
    real_hamiltonian, real_optimcon = module.hamiltonian, module.optimcon

    def hamiltonian_then_snapshot(*args, **kwargs):
        result = real_hamiltonian(*args, **kwargs)
        np.random.seed(20261105)
        states['before'] = np.random.get_state()
        return result

    def snapshot_then_optimcon(*args, **kwargs):
        states['after'] = np.random.get_state()
        return real_optimcon(*args, **kwargs)

    monkeypatch.setattr(module, 'hamiltonian', hamiltonian_then_snapshot)
    monkeypatch.setattr(module, 'optimcon', snapshot_then_optimcon)
    run_up_to_the_optimiser()

    # The Mersenne Twister's key and position are both unmoved
    assert np.array_equal(states['before'][1], states['after'][1])
    assert states['before'][2] == states['after'][2]

    # And the guess was reached, so the comparison above is about the draw
    assert len(captured_calls) == 1
    assert np.unique(captured_calls[0][1]).size == 60
