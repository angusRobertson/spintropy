"""Steady-state tests for experiments/hyperpol/solid_effect.py.

solid_effect.m asks evolution() for the steady state with

    answer=evolution(spin_system,H+1i*R,coils,-R*rho_eq,[],[],'total');

so the time step and the step count it passes are empty, and its grumble
asks for parameters.time_step and parameters.n_steps only when calc_type is
'time_dependence' or 'trajectory'. A steady-state call that passed
parameters['time_step'] and parameters['n_steps'] instead would give a caller
who sets neither key a KeyError where the .m runs. The examples that call
solid_effect set both keys for their time-dependence half before they ask for
the steady state, so they cannot show it.

The tests run the steady-state branch on one electron and one proton, and
each fails with that KeyError on such a call:

- without the two keys, with a spy on evolution() that shows the 'total'
  call receiving None for both, as the .m passes [] for both;
- with the two keys and without them, which must give the same answer,
  because 'total' reads neither. The first is the examples' call;
- undriven and uncoupled, where the steady state is the thermal equilibrium
  itself. With no microwave and no coupling the Hamiltonian is a sum of Lz
  terms, which commutes with the equilibrium state, and with the unit-state
  singularity removed every other state relaxes, so the equilibrium is the
  one stationary state. The answer is then its projection
  onto each spin's Lz, which holds whatever solver evolution() uses.

A fourth test sets the two keys to text, which evolution() refuses as a time
step and as a step count. solid_effect.m never reads either key for the
steady state, whatever it holds, so the request runs and gives the answer of
the request without them, and the 'total' call still receives None for both.
A call that passes the keys fails it with evolution()'s
"timestep argument must be numeric.", and so does a call that forwards the
keys only when they are present, which passes the first three.

A fifth test runs the steady state through evolution() wrapped in beartype,
which checks each argument and the answer against evolution()'s annotations,
as the runtime type tier does. evolution()'s grumble accepts None for both,
as evolution.m's accepts [], so the annotations of the time step and the step
count must accept None too.

Coverage: SCOPE31-PARTIAL -- this pins the steady-state branch's call into
evolution(). The time-dependence and trajectory branches, the average
Hamiltonian theories and the grumble are not covered here.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, equilibrium, hamiltonian, relaxation, solid_effect, state

# The module whose evolution global the spy replaces
SOLID_EFFECT_MODULE = importlib.import_module('spintropy.experiments.hyperpol.solid_effect')

# The microwave power and nuclear frequency of the solid effect examples, rad/s
MW_POWER = 2 * np.pi * 250e3
NUCLEAR_FREQUENCY = 2 * np.pi * 144.76e6


def _dense(x):
    """Densify a sparse or dense array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _electron_proton_pair():
    """One electron and one proton at 3.4 T and 4.2 K, uncoupled, each spin relaxing at its own rates."""

    sys = {'magnet': 3.4, 'isotopes': ['E', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [2.0023193, 0.0]},
        'relaxation': ['t1_t2'],
        'r1_rates': [1e2, 1.0],
        'r2_rates': [1e4, 1e2],
        'temperature': 4.2,
        'equilibrium': 'IME',
        'rlx_keep': 'labframe',
    }
    spin_system = create(sys, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _steady_state_parameters(mw_power):
    """A steady-state request that sets neither parameters['time_step'] nor parameters['n_steps']."""
    return {'mw_pwr': mw_power, 'theory': 'exact', 'nuclear_frq': NUCLEAR_FREQUENCY, 'calc_type': 'steady_state'}


def _evolution_spy(monkeypatch):
    """Record the step length, step count and output of every evolution() call, and forward it."""

    real_evolution = SOLID_EFFECT_MODULE.evolution
    seen = []

    def spy(*args):
        seen.append((args[4], args[5], args[6]))
        return real_evolution(*args)

    monkeypatch.setattr(SOLID_EFFECT_MODULE, 'evolution', spy)
    return seen


def test_a_steady_state_needs_neither_a_time_step_nor_a_step_count(monkeypatch):
    """solid_effect.m passes [] [] to evolution(...,'total'), so it reads neither parameter."""
    # Ask for the steady state with neither key set, recording what evolution() receives
    seen = _evolution_spy(monkeypatch)
    answer = solid_effect(_electron_proton_pair(), _steady_state_parameters(MW_POWER))

    # One 'total' call with no step length and no step count, and one real value per spin
    assert seen == [(None, None, 'total')]
    assert answer.shape == (2, 1)
    assert np.isrealobj(answer)
    assert np.all(np.isfinite(answer))


def test_a_steady_state_is_the_same_with_or_without_the_time_keys():
    """The examples set both keys before they ask for the steady state; 'total' reads neither."""
    # The request without the two keys, and the examples' request with them
    without_keys = _steady_state_parameters(MW_POWER)
    with_keys = dict(without_keys, time_step=0.01, n_steps=1000)

    # The same steady state from either request
    answer_without_keys = solid_effect(_electron_proton_pair(), without_keys)
    answer_with_keys = solid_effect(_electron_proton_pair(), with_keys)

    np.testing.assert_array_equal(answer_without_keys, answer_with_keys)


def test_an_undriven_uncoupled_steady_state_is_the_thermal_equilibrium():
    """With no microwave and no coupling nothing moves the equilibrium, so it is the steady state."""

    # The steady state of the undriven pair
    answer = solid_effect(_electron_proton_pair(), _steady_state_parameters(0.0))

    # The equilibrium state and the coils, built on a fresh system as the function builds them
    spin_system = _electron_proton_pair()
    lab_hamiltonian, anisotropic_parts = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
    rho_eq = _dense(equilibrium(spin_system, lab_hamiltonian, anisotropic_parts, [0, 0, 0]))
    coils = np.column_stack([_dense(state(spin_system, ['Lz'], [n])).ravel() for n in range(2)])
    expected = np.real(coils.conj().T @ rho_eq)

    # The electron is polarised, so the identity is tested on a value well away from zero
    assert abs(expected[0, 0]) > 1e-2
    np.testing.assert_allclose(answer, expected, rtol=1e-9, atol=1e-15)


def test_a_steady_state_reads_neither_time_key_whatever_it_holds(monkeypatch):
    """solid_effect.m checks the two keys only for the other two calc types, and passes [] [] here."""
    # Text in both keys, which evolution() refuses as a time step and as a step count
    without_keys = _steady_state_parameters(MW_POWER)
    with_unread_keys = dict(without_keys, time_step='never read', n_steps='never read')

    # The request that carries them, recording what evolution() receives, then the request without them
    seen = _evolution_spy(monkeypatch)
    answer_with_unread_keys = solid_effect(_electron_proton_pair(), with_unread_keys)
    answer_without_keys = solid_effect(_electron_proton_pair(), without_keys)

    # Neither key reached the 'total' call, and the steady state is the one without them
    assert seen == [(None, None, 'total'), (None, None, 'total')]
    np.testing.assert_array_equal(answer_with_unread_keys, answer_without_keys)


def test_the_steady_state_call_meets_the_annotations_of_evolution(monkeypatch):
    """The None, None of the steady-state call is admitted by evolution()'s signature as well as by its grumble."""

    # beartype checks every argument and the answer against the annotations, as the runtime type tier does
    beartype = pytest.importorskip('beartype', reason='beartype, a development dependency, checks annotations').beartype

    # The steady state through the unchecked evolution(), then through the checked one
    answer_unchecked = solid_effect(_electron_proton_pair(), _steady_state_parameters(MW_POWER))
    monkeypatch.setattr(SOLID_EFFECT_MODULE, 'evolution', beartype(SOLID_EFFECT_MODULE.evolution))
    answer_checked = solid_effect(_electron_proton_pair(), _steady_state_parameters(MW_POWER))

    np.testing.assert_array_equal(answer_checked, answer_unchecked)


def test_the_callers_relaxation_settings_stay_as_create_made_them():
    """solid_effect.m writes rlx.equilibrium on its own copy of the struct."""
    spin_system = _electron_proton_pair()
    solid_effect(spin_system, _steady_state_parameters(MW_POWER))
    assert spin_system['rlx']['equilibrium'] == 'IME'


def test_a_steady_state_is_the_same_after_a_steady_state_on_the_same_system():
    """Each branch sets what it needs, so nothing that a call leaves behind can reach the next call."""
    spin_system = _electron_proton_pair()
    first = solid_effect(spin_system, _steady_state_parameters(MW_POWER))
    second = solid_effect(spin_system, _steady_state_parameters(MW_POWER))
    np.testing.assert_array_equal(first, second)


def test_a_later_relaxation_on_the_callers_system_is_the_one_before_the_call():
    """A steady state writes rlx.equilibrium='zero' in the .m's own copy: the caller's relaxation() stays as it was."""
    spin_system = _electron_proton_pair()
    before = _dense(relaxation(spin_system, [0, 0, 0]))
    solid_effect(spin_system, _steady_state_parameters(MW_POWER))
    after = _dense(relaxation(spin_system, [0, 0, 0]))
    np.testing.assert_array_equal(after, before)
