"""Tests for experiments/hp_acquire.py.

`hp_acquire.m` projects the pulse and echo operators into its own copy of `parameters`, which dies
with the call. `hp_acquire` must not write them into the dict its caller still holds.

What is asserted here:

- **The caller's dict comes back as it went in**, with and without the echo: same keys, same objects.
- **The sequence's numbers do not move**: the signal is the one the pulse and the evolution give when
  they are written out step by step.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict and the assembly of one call. It does not
cover the decoupling branch.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, evolution, hamiltonian, hp_acquire, operator, state, step


@pytest.fixture(scope='module')
def system():
    """One 1H in sphten-liouv, its Hamiltonian and zero relaxation and kinetics."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    return spin_system, H, sps.csc_matrix(H.shape)


def _parameters(spin_system, **extra):
    """Everything the grumble asks of a run with no echo."""
    parameters: dict = {
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'pulse_op': operator(spin_system, 'Ly', '1H'),
        'pulse_angle': np.pi / 2,
        'decouple': [],
        'spc_dim': 1,
        'sweep': 1000.0,
        'npoints': 4,
    }
    parameters.update(extra)
    return parameters


@pytest.mark.parametrize('with_echo', [False, True], ids=['no echo', 'echo'])
def test_the_callers_parameters_come_back_as_they_went_in(system, with_echo):
    spin_system, H, zero = system
    extra = {}
    if with_echo:
        extra = {'echo_time': 1e-3, 'echo_oper': operator(spin_system, 'Lx', '1H'), 'echo_angle': np.pi}
    parameters = _parameters(spin_system, **extra)
    before = dict(parameters)
    hp_acquire(spin_system, parameters, H, zero, zero)
    assert parameters.keys() == before.keys()
    for key, value in before.items():
        assert parameters[key] is value, key


def test_the_signal_is_the_pulse_and_the_evolution_written_out(system):
    spin_system, H, zero = system
    parameters = _parameters(spin_system)
    fid = hp_acquire(spin_system, parameters, H, zero, zero)
    rho = step(spin_system, parameters['pulse_op'], parameters['rho0'], np.pi / 2)
    expected = evolution(spin_system, H, parameters['coil'], rho, 1e-3, 3, 'observable')
    np.testing.assert_array_equal(np.asarray(fid), np.asarray(expected))
