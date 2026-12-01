"""Tests for experiments/nmr_liquids/noesy.py.

`noesy.m` sets its `oldschool` default and its decoupled `rho0` on its own copy of the structure.
`noesy` must not write them into the dict its caller still holds.

What is asserted here:

- **The caller's dict comes back as it went in**, with and without the decoupling list.
- **The numbers do not move**: the default gives what `oldschool=False` gives when it is passed in.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict and the one default. It does not pin the
spectrum against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, noesy, state


@pytest.fixture(scope='module')
def system():
    """One 1H in sphten-liouv, its Hamiltonian and zero relaxation and kinetics."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    return spin_system, H, sps.csc_matrix(H.shape)


def _parameters(spin_system, **extra):
    parameters = {
        'spins': ['1H'],
        'rho0': state(spin_system, 'Lz', '1H'),
        'sweep': [2000.0, 1000.0],
        'npoints': [2, 3],
        'tmix': 1e-3,
    }
    parameters.update(extra)
    return parameters


@pytest.mark.parametrize('extra', [{}, {'decouple': []}], ids=['no list', 'empty list'])
def test_the_callers_parameters_come_back_as_they_went_in(system, extra):
    spin_system, H, zero = system
    parameters = _parameters(spin_system, **extra)
    before = dict(parameters)
    noesy(spin_system, parameters, H, zero, zero)
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']


def test_the_default_gives_what_oldschool_false_gives(system):
    spin_system, H, zero = system
    by_default = noesy(spin_system, _parameters(spin_system), H, zero, zero)
    passed_in = noesy(spin_system, _parameters(spin_system, oldschool=False), H, zero, zero)
    for key in ('cos', 'sin'):
        np.testing.assert_array_equal(np.asarray(by_default[key]), np.asarray(passed_in[key]))
