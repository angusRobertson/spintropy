"""Tests for src/spintropy/kernel/pulses/iserstep.py: the state a user's generator is handed.

`iserstep.m` dereferences the generator handle and calls it on the state of every stage: `L(t,rho_a)`,
`L(t+dt/2,rho_mid)`, `L(t+dt,rho_b)`, and so on through each method. Under `sys.enable={'gpu'}`, `step.m` uploads the
state and returns a gpuArray, so in MATLAB every stage after the first hands the generator a gpuArray, and the
generator's own literal builds a gpuArray from it. A Python generator is NumPy code, which refuses a CuPy array,
so `iserstep` gathers the state before every generator call, and `step()` moves the host generator to the device.

What is tested:

- every method hands its generator host arrays only, when `step()` returns device arrays, and gives the answer the
  host run gives, exactly: the device stand-in computes in NumPy, so nothing but the gather differs;
- under the CPU backend the generator is handed the very object `step()` returned, so the CPU path copies nothing;
- the same on CuPy itself, where a CUDA device is present.

The generator is state-dependent and refuses a device array the way a NumPy generator does: it converts its state
with `np.asarray`, which a device array refuses with TypeError, as CuPy's does.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.kernel.pulses.iserstep as iserstep_module
from _device_standin import DeviceArray, install_cupy_backend, install_device_backend
from spintropy import iserstep

METHODS = ('PWCL', 'LG2', 'LG4', 'LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8', 'RKMK-RKF45')

# A two-level Liouville-space state and a step short enough for every method
RHO_A = np.array([0.8 + 0.1j, 0.3 - 0.2j])
TIME_STEP = 0.05


def _spin_system(enable=()):
    """What `step` and its clean-up read, for a state vector."""
    return {
        'sys': {'enable': list(enable), 'disable': [], 'output': 'hush'},
        'bas': {'formalism': 'sphten-liouv'},
        'tols': {'small_matrix': 200, 'dense_matrix': 0.25, 'prop_chop': 1e-14},
    }


class _Generator:
    """A state-dependent Hermitian generator that records every state it is handed."""

    def __init__(self):
        self.received = []

    def __call__(self, time, state):
        self.received.append(state)
        x = np.asarray(state).ravel()
        coupling = 0.4 + 0.1 * abs(x[0]) ** 2
        return np.array([[0.7 + time, coupling], [coupling, -0.3 * abs(x[1]) ** 2]], dtype=complex)


def _device_step(host_step):
    """`step()` as the GPU's returns it: the host step's answer, on the stand-in device."""

    def device_step(spin_system, generator, rho, time_step):
        host_rho = rho.array if isinstance(rho, DeviceArray) else rho
        return DeviceArray(host_step(spin_system, generator, host_rho, time_step))

    return device_step


@pytest.fixture
def device_steps(monkeypatch):
    """The stand-in backend, and a `step()` that returns stand-in device arrays."""
    install_device_backend(monkeypatch)
    monkeypatch.setattr(iserstep_module, 'step', _device_step(iserstep_module.step))


@pytest.mark.parametrize('method', METHODS)
def test_every_generator_call_is_handed_a_host_state(device_steps, method):
    """The stage states are `step()`'s device answers, and the first is a device state too, as a caller passing
    `step()`'s last answer back in hands it one."""
    generator = _Generator()
    answer = iserstep(_spin_system(), [generator, 0.1, method], DeviceArray(RHO_A), TIME_STEP)
    assert len(generator.received) >= (1 if method == 'PWCL' else 2)
    assert all(isinstance(state, np.ndarray) for state in generator.received)
    assert isinstance(answer, DeviceArray)


@pytest.mark.parametrize('method', METHODS)
def test_the_device_run_gives_the_host_answer(monkeypatch, method):
    host_answer = iserstep(_spin_system(), [_Generator(), 0.1, method], RHO_A, TIME_STEP)
    install_device_backend(monkeypatch)
    monkeypatch.setattr(iserstep_module, 'step', _device_step(iserstep_module.step))
    device_answer = iserstep(_spin_system(), [_Generator(), 0.1, method], RHO_A, TIME_STEP)
    np.testing.assert_array_equal(device_answer.array, host_answer)


@pytest.mark.parametrize('method', METHODS)
def test_on_the_cpu_the_generator_is_handed_steps_own_answer(monkeypatch, method):
    """The gather is the identity under the NumPy backend: the generator sees the object `step()` returned."""
    returned = []
    host_step = iserstep_module.step

    def recording_step(spin_system, generator, rho, time_step):
        answer = host_step(spin_system, generator, rho, time_step)
        returned.append(answer)
        return answer

    monkeypatch.setattr(iserstep_module, 'step', recording_step)
    generator = _Generator()
    iserstep(_spin_system(), [generator, 0.1, method], RHO_A, TIME_STEP)
    assert generator.received[0] is RHO_A
    assert all(any(state is answer for answer in returned) for state in generator.received[1:])


def test_a_constant_generator_gives_the_exponential(device_steps):
    """PWCL with a constant generator is one exponential step, on the device as on the host."""
    generator = np.array([[0.5, 0.2], [0.2, -0.1]], dtype=complex)
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    expected = eigenvectors @ np.diag(np.exp(-1j * eigenvalues * TIME_STEP)) @ eigenvectors.conj().T @ RHO_A
    answer = iserstep(_spin_system(), [lambda time, state: generator, 0.0, 'PWCL'], RHO_A, TIME_STEP)
    np.testing.assert_allclose(answer.array, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('method', ['LG2', 'LG4', 'RKMK4', 'RKMK-DP5'])
def test_on_cupy_every_generator_call_is_handed_a_host_state(monkeypatch, method):
    """`step()` under 'gpu' uploads and returns CuPy arrays; the generator still sees NumPy arrays. Skipped where CuPy
    or a device is absent."""
    host_answer = iserstep(_spin_system(), [_Generator(), 0.1, method], RHO_A, TIME_STEP)
    cupy = install_cupy_backend(monkeypatch)
    generator = _Generator()
    answer = iserstep(_spin_system(['gpu']), [generator, 0.1, method], RHO_A, TIME_STEP)
    assert isinstance(answer, cupy.ndarray)
    assert all(isinstance(state, np.ndarray) for state in generator.received)
    np.testing.assert_allclose(cupy.asnumpy(answer), host_answer, rtol=1e-12, atol=1e-12)
