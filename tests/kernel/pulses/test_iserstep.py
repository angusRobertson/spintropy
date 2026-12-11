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
- the same on CuPy itself, where a CUDA device is present;
- LG4A's final exponent, which since upstream's b6aff42b (#669) holds the whole commutator of Appendix A.1: a
  commuting quadratic field is integrated exactly, one step with a Hermitian generator is unitary, and the global
  error falls as the fourth power of the step on a rotating field with a closed-form solution and on a
  state-dependent generator against an independent Runge-Kutta solution. With the bracket the code had before, the
  first two fail outright and the observed orders are three.

The generator is state-dependent and refuses a device array the way a NumPy generator does: it converts its state
with `np.asarray`, which a device array refuses with TypeError, as CuPy's does.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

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


# ---------------------------------------------------------------------------
# LG4A: the final exponent of Appendix A.1, https://doi.org/10.1088/0305-4470/39/19/S07
# ---------------------------------------------------------------------------

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]])
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)

# A normalised two-level state vector with weight on both levels and a relative phase
PSI_A = np.array([0.8, 0.36 + 0.48j])


def _evolve(generator, duration, steps, method='LG4A'):
    """The state at `duration`, from PSI_A at time zero, in `steps` equal steps."""
    time_step = duration / steps
    state = PSI_A
    for n in range(steps):
        state = iserstep(_spin_system(), [generator, n * time_step, method], state, time_step)
    return state


def _exponential(generator):
    """exp(-1i*generator) of a Hermitian matrix, by its eigensystem."""
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    return eigenvectors @ np.diag(np.exp(-1j * eigenvalues)) @ eigenvectors.conj().T


def _rotating_field(time, state):
    """A transverse field of 0.6 rad/s turning at 1.7 rad/s about z, with a 0.25 rad/s offset."""
    return 0.6 * (np.cos(1.7 * time) * PAULI_X + np.sin(1.7 * time) * PAULI_Y) + 0.25 * PAULI_Z


def _rotating_field_answer(duration):
    """The exact state: static in the frame turning with the field, where the offset is 0.25 - 1.7/2."""
    frame = _exponential(0.5 * 1.7 * duration * PAULI_Z)
    return frame @ _exponential(duration * (0.6 * PAULI_X + (0.25 - 1.7 / 2) * PAULI_Z)) @ PSI_A


def _mean_field(time, state):
    """A generator that depends on the state through its own polarisation, and on time."""
    polarisation = np.real(np.vdot(state, PAULI_Z @ state))
    return 0.7 * PAULI_X + 0.2 * np.cos(0.9 * time) * PAULI_Y + (0.3 + 0.6 * polarisation) * PAULI_Z


def _observed_orders(errors):
    """The convergence order between successive halvings of the step."""
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


def test_lg4a_integrates_a_commuting_quadratic_field_exactly():
    """Every stage generator is a multiple of Z, so every commutator is zero and the exponent is Simpson's rule
    on the stage values, which is exact for a quadratic: the phase is the integral of 1+t^2 over [0,1], 4/3.

    A bracket that is not a commutator leaves a product of two commuting anti-Hermitian matrices in the exponent,
    which is Hermitian, so the step stops being unitary and the norm drifts: both are checked.
    """
    answer = _evolve(lambda time, state: (1 + time**2) * PAULI_Z, 1.0, 8)
    expected = _exponential((4 / 3) * PAULI_Z) @ PSI_A
    np.testing.assert_allclose(answer, expected, rtol=0, atol=1e-13)
    assert abs(np.linalg.norm(answer) - 1.0) < 1e-13


@pytest.mark.parametrize('generator', [_rotating_field, _mean_field], ids=['rotating-field', 'mean-field'])
def test_lg4a_step_is_unitary_for_a_hermitian_generator(generator):
    """The exponent is a sum of anti-Hermitian stage values and of commutators of them, so it is anti-Hermitian
    and one step keeps the norm to rounding, however long the step."""
    answer = iserstep(_spin_system(), [generator, 0.3, 'LG4A'], PSI_A, 0.4)
    assert abs(np.linalg.norm(answer) - 1.0) < 1e-13


def test_lg4a_is_fourth_order_on_a_rotating_field():
    """Against the exact rotating-frame solution after 1.5 s: halving the step divides the error by sixteen.

    The observed order tends to four as the fifth-order term dies away, so 0.1 is allowed at these steps. MATLAB's
    LG4A, on upstream's two test problems of this kind, is within 0.001 and 0.015 of four at sixteen to sixty-four
    steps.
    """
    expected = _rotating_field_answer(1.5)
    errors = [np.linalg.norm(_evolve(_rotating_field, 1.5, steps) - expected) for steps in (12, 24, 48)]
    assert errors[-1] > 1e-11
    np.testing.assert_allclose(_observed_orders(errors), [4.0, 4.0], rtol=0, atol=0.1)


def test_lg4a_is_fourth_order_on_a_state_dependent_generator():
    """Against an eighth-order Runge-Kutta solution of the same nonlinear equation, integrated to 1e-13.

    The reference never exponentiates and shares no code with the solver under test.
    """

    def right_hand_side(time, state):
        return -1j * _mean_field(time, state) @ state

    reference = solve_ivp(right_hand_side, [0.0, 1.5], PSI_A, method='DOP853', rtol=1e-13, atol=1e-14).y[:, -1]
    errors = [np.linalg.norm(_evolve(_mean_field, 1.5, steps) - reference) for steps in (12, 24, 48)]
    assert errors[-1] > 1e-11
    np.testing.assert_allclose(_observed_orders(errors), [4.0, 4.0], rtol=0, atol=0.1)
