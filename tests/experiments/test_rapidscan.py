"""Tests for the thermal equilibrium of experiments/rapidscan.py.

`rapidscan.m` starts from `rho=equilibrium(spin_system)`, under '% Isotropic
thermal equilibrium'. The experiment is stopped there, on the spin system of the
one example that calls it, so nothing is propagated.

Coverage: PARTIAL -- this pins the equilibrium's call and the state it gives. It
is not full coverage of src/spintropy/experiments/rapidscan.py.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import DeviceArray, DeviceSparse, device_step, install_device_backend
from spintropy import assume, basis, create, equilibrium, hamiltonian

module = importlib.import_module('spintropy.experiments.rapidscan')

PARAMETERS = {'mw_pwr': 2 * np.pi * 1e3, 'sweep': [-0.011, -0.003], 'nsteps': 500, 'timestep': 1e-8}


class _ReachedTheEquilibrium(Exception):
    """Raised by the recording equilibrium: nothing after the state is needed here."""


def _nitroxide() -> dict:
    """The spin system of the rapid scan nitroxide example."""
    sys = {'magnet': 3.5, 'isotopes': ['14N', 'E'], 'output': 'hush'}
    hyperfine = np.array([[0.6178, 0, 0.3161], [0, 0.5633, 0], [0.3161, 0, 4.1115]]) * 1e7
    inter = {
        'zeeman': {
            'matrix': [
                np.zeros((3, 3)),
                np.array([[2.0104, 0.0000, 0.0001], [0.0000, 2.0064, 0.0000], [0.0001, 0.0000, 2.0021]]),
            ]
        },
        'coupling': {'matrix': [[None, hyperfine], [hyperfine, None]]},
        'relaxation': ['redfield'],
        'rlx_keep': 'secular',
        'equilibrium': 'dibari',
        'temperature': 100,
        'tau_c': [2e-11],
    }
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _dense(state: np.ndarray | sps.spmatrix) -> np.ndarray:
    """The state as a plain array, whichever storage it came in."""
    return state.toarray() if sps.issparse(state) else state


class TestTheEquilibriumIsTheIsotropicOne:
    """`rho=equilibrium(spin_system)`, under '% Isotropic thermal equilibrium'."""

    def test_equilibrium_is_handed_the_spin_system_alone(self, monkeypatch):
        """One argument, the spin system the experiment was given, and no keywords:
        a lab-frame Hamiltonian passed in is the older form of the .m."""
        calls = []

        def recording_equilibrium(*args, **kwargs):
            calls.append((args, kwargs))
            raise _ReachedTheEquilibrium()

        monkeypatch.setattr(module, 'equilibrium', recording_equilibrium)
        spin_system = _nitroxide()
        with pytest.raises(_ReachedTheEquilibrium):
            module.rapidscan(spin_system, PARAMETERS)

        args, kwargs = calls[0]
        assert len(args) == 1
        assert args[0] is spin_system
        assert kwargs == {}

    def test_the_older_two_argument_form_gives_the_same_state(self):
        """Identity, on the example's own spin system: `equilibrium(spin_system)`
        builds the lab-frame left-side Hamiltonian itself, so its state is the one
        built from an `H` passed in, to the last bit."""
        spin_system = _nitroxide()
        one_argument = _dense(equilibrium(spin_system))
        H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        two_argument = _dense(equilibrium(spin_system, H))
        assert np.array_equal(one_argument, two_argument)
        assert np.max(np.abs(one_argument)) > 0


class TestADeviceState:
    """Pass 1 detects the host equilibrium; every later pass detects `step()`'s device state. rapidscan moves the coil
    to the device once, at the first device pass, and gathers each point."""

    def test_the_device_sweep_is_the_host_sweep_and_the_coil_moves_once(self, monkeypatch):
        spin_system = _nitroxide()
        parameters = dict(PARAMETERS, nsteps=4)
        host_axis, host_spectrum = module.rapidscan(spin_system, parameters)
        backend = install_device_backend(monkeypatch)
        monkeypatch.setattr(module, 'step', device_step(module.step))
        uploads = []
        host_to_gpu = backend.to_gpu

        def recording_to_gpu(value):
            uploads.append(not isinstance(value, (DeviceArray, DeviceSparse)))
            return host_to_gpu(value)

        monkeypatch.setattr(backend, 'to_gpu', recording_to_gpu)
        device_axis, device_spectrum = module.rapidscan(spin_system, parameters)
        assert np.array_equal(device_axis, host_axis)
        assert type(device_spectrum) is np.ndarray
        assert np.array_equal(device_spectrum, host_spectrum)
        assert uploads.count(True) == 1
