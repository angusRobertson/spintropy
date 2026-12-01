"""Tests for src/spintropy/experiments/nmr_solids/redor.py: the echo detections on a device state.

Under 'gpu', `step.m` returns gpuArrays, so from the first rotor period on, both REDOR trajectories are on the device,
and `redor.m` detects them there and gathers each echo on the store into its host arrays. redor.py moves the coil to
the device at the first rotor period and gathers only each echo; the zero-time detections stay on the host, where
the input state is.

The fixture is a 13C-15N pair in sphten-liouv, with a 13C chemical shift, zero relaxation and kinetics, the static
rotating-frame Hamiltonian of the 'nmr' assumptions and one spatial point, so the echoes move with the cycle count
but are not dephased: REDOR recouples only an anisotropic coupling under MAS, which this fixture leaves out. The
device run is compared with the host run: the stand-in computes in NumPy, so the echoes must be equal exactly. With
no rotor period elapsed, both echoes are the initial overlap, which pins the host run to a closed form.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.experiments.nmr_solids.redor as redor_module
from _device_standin import DeviceArray, DeviceSparse, device_step, install_device_backend
from spintropy import assume, basis, create, hamiltonian, state
from spintropy.kernel.backend import to_cpu as backend_to_cpu


@pytest.fixture(scope='module')
def problem():
    """A dipolar 13C-15N pair, its static Hamiltonian, and REDOR parameters for zero, one and two rotor cycles."""
    sys = {'magnet': 9.4, 'isotopes': ['13C', '15N'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [10.0, 0.0]},
        'coordinates': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
    }
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    zero = sps.csc_matrix(H.shape, dtype=complex)
    rho0 = state(spin_system, 'Lx', '13C')
    parameters = {
        'spins': ['13C', '15N'],
        'ncycles': [0, 1, 2],
        'rate': 1e4,
        'rho0': rho0,
        'coil': rho0,
        'spc_dim': 1,
    }
    return spin_system, parameters, H, zero, zero


def _echoes(problem):
    """The REDOR curve, reference, dephased and difference rows, for the problem's cycle counts."""
    spin_system, parameters, H, R, K = problem
    return redor_module.redor(spin_system, dict(parameters), H, R, K)


def test_with_no_rotor_period_both_echoes_are_the_initial_overlap(problem):
    spin_system, parameters, H, R, K = problem
    curve = redor_module.redor(spin_system, dict(parameters, ncycles=[0]), H, R, K)
    rho0 = parameters['rho0'].toarray() if sps.issparse(parameters['rho0']) else parameters['rho0']
    overlap = np.vdot(rho0, rho0)
    assert curve.shape == (3, 1)
    np.testing.assert_allclose(curve[:, 0], [overlap, overlap, 0.0], rtol=1e-12, atol=1e-12)


class TestADeviceState:
    def test_the_device_echoes_are_the_host_echoes_and_only_echoes_are_gathered(self, problem, monkeypatch):
        host_answer = _echoes(problem)
        install_device_backend(monkeypatch)
        monkeypatch.setattr(redor_module, 'step', device_step(redor_module.step))
        gathered = []
        host_to_cpu = backend_to_cpu

        def recording_to_cpu(value):
            gathered.append(value)
            return host_to_cpu(value)

        monkeypatch.setattr(redor_module, 'to_cpu', recording_to_cpu, raising=False)
        device_answer = _echoes(problem)
        assert type(device_answer) is np.ndarray and device_answer.shape == (3, 3)
        assert np.array_equal(device_answer, host_answer)
        assert not np.isclose(host_answer[0, 1], host_answer[0, 0]), 'the reference echo never moved'
        device_gathers = [value for value in gathered if isinstance(value, (DeviceArray, DeviceSparse))]
        assert len(device_gathers) == 4
        assert all(np.prod(value.shape) == 1 for value in device_gathers)
