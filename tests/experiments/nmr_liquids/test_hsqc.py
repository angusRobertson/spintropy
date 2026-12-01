"""Tests for experiments/nmr_liquids/hsqc.py.

`hsqc.m` fills in `parameters.rho0` and `parameters.coil` on its own copy of the structure, when the
caller supplied none. `hsqc` must not write them into the dict its caller still holds.

What is asserted here:

- **The caller's dict gets no `rho0` and no `coil`.**
- **The numbers do not move**: the defaults give what the same states give when they are passed in.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict and the two defaults. It does not pin the
spectrum against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, hsqc, state


@pytest.fixture(scope='module')
def system():
    """A 13C-1H pair with a J-coupling, its Hamiltonian and zero relaxation and kinetics."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['13C', '1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [50.0, 2.0]}, 'coupling': {'scalar': [[0.0, 140.0], [0.0, 0.0]]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    return spin_system, H, sps.csc_matrix(H.shape)


def _parameters(**extra):
    parameters = {
        'spins': ['13C', '1H'],
        'J': 140.0,
        'sweep': [2000.0, 1000.0],
        'npoints': [2, 3],
        'decouple_f1': [],
        'decouple_f2': [],
    }
    parameters.update(extra)
    return parameters


def test_the_caller_gets_no_initial_or_detection_state(system):
    spin_system, H, zero = system
    parameters = _parameters()
    before = dict(parameters)
    hsqc(spin_system, parameters, H, zero, zero)
    assert parameters.keys() == before.keys()


def test_the_defaults_give_what_the_same_states_give_when_passed_in(system):
    spin_system, H, zero = system
    by_default = hsqc(spin_system, _parameters(), H, zero, zero)
    rho0 = state(spin_system, 'Lz', '1H', 'cheap')
    coil = state(spin_system, 'L+', '1H', 'cheap')
    passed_in = hsqc(spin_system, _parameters(rho0=rho0, coil=coil), H, zero, zero)
    for key in ('pos', 'neg'):
        np.testing.assert_array_equal(np.asarray(by_default[key]), np.asarray(passed_in[key]))
