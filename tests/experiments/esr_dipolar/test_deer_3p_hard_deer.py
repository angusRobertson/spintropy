"""Tests for experiments/esr_dipolar/deer_3p_hard_deer.py: a sparse refocus answer goes into the full stack.

In Liouville space evolution()'s 'refocus' output comes back sparse whenever
clean_up leaves it so, which is every time under sys.enable=['paranoia']. MATLAB's
rho_stack(:,end:-1:1)=... takes a sparse right-hand side into a full left-hand
side, and numpy's slice assignment does not.

Coverage: SCOPE31-PARTIAL. This pins that one assignment.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.experiments.esr_dipolar.deer_3p_hard_deer as hard_module
from _device_standin import DeviceArray, device_step, install_device_backend, to_host
from spintropy import assume, basis, create, deer_3p_hard_deer, hamiltonian, operator, state

# What deer_3p_hard_deer.m returned for the paranoid input below, MATLAB R2025b
MATLAB_TRACE = np.array(
    [
        7.747490027992797e-10 + 3.535533544831916e-01j,
        -2.470503428790918e-06 + 3.528543686991187e-01j,
        -3.814618111207604e-06 + 3.507542582846871e-01j,
        3.873955676221043e-06 + 3.472788625923278e-01j,
        2.053021733163136e-06 + 3.424439666957114e-01j,
        1.734723475976807e-18 + 3.362492216234410e-01j,
    ]
)


def run_deer(enable):
    """The sequence on two coupled electrons, as small as a DEER run gets."""
    spin_system = create(
        {'magnet': 0.33, 'isotopes': ['E', 'E'], 'output': 'hush', 'enable': enable},
        {'zeeman': {'scalar': [2.0023, 2.05]}, 'coupling': {'scalar': [[None, 1e6], [None, None]]}},
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'esr'))
    zero = sps.csc_matrix(H.shape, dtype=complex)
    parameters = {
        'rho0': state(spin_system, 'Lz', 'E'),
        'coil_prob': state(spin_system, ['L-'], [0]),
        'stepsize': 1e-8,
        'nsteps': 5,
        'ex_prob': operator(spin_system, ['Lx'], [0]),
        'ex_pump': operator(spin_system, ['Lx'], [1]),
        'output': 'brief',
    }
    return deer_3p_hard_deer(spin_system, parameters, H, zero, zero)['deer_trace']


def test_the_paranoid_input_gives_the_trace_of_the_dot_m():
    """zte_tol is NaN under paranoia, so clean_up returns the refocus answer sparse, and the full stack takes it."""

    trace = run_deer(['paranoia'])

    assert trace.shape == (1, 6)
    assert np.max(np.abs(trace.ravel() - MATLAB_TRACE)) < 1e-12


def test_a_sparse_refocus_answer_changes_no_number(monkeypatch):
    """The same run with only the refocus answer made sparse gives the same trace, to the last bit."""

    plain_trace = run_deer([])
    real_evolution = hard_module.evolution
    seen_outputs = []

    def sparse_refocus(spin_system, L, coil, rho, timestep, nsteps, output):
        answer = real_evolution(spin_system, L, coil, rho, timestep, nsteps, output)
        seen_outputs.append(output)
        return sps.csc_matrix(answer) if output == 'refocus' else answer

    monkeypatch.setattr(hard_module, 'evolution', sparse_refocus)
    sparse_trace = run_deer([])

    assert 'refocus' in seen_outputs
    assert np.array_equal(sparse_trace, plain_trace)


def test_the_default_tolerances_still_give_the_same_physics():
    """An input that has always worked: default tolerances agree with the paranoid answer of the .m."""

    trace = run_deer([])

    assert np.max(np.abs(trace.ravel() - MATLAB_TRACE)) < 1e-6


def test_the_stack_stays_full_after_the_refocus(monkeypatch):
    """rho_stack is full before the assignment and the .m's subsasgn keeps it full, so the third pulse sees it full."""

    real_step = hard_module.step
    stacks_seen = []

    def recording_step(spin_system, L, rho, time_step):
        stacks_seen.append(rho)
        return real_step(spin_system, L, rho, time_step)

    monkeypatch.setattr(hard_module, 'step', recording_step)
    run_deer(['paranoia'])

    assert isinstance(stacks_seen[-1], np.ndarray)
    assert stacks_seen[-1].shape == (16, 6)


if __name__ == '__main__':
    pytest.main([__file__])


class TestADeviceStack:
    """Under 'gpu', `step()` returns the stack on the device, as `step.m` returns a gpuArray, and the refocus answer
    comes back from `evolution()` on the host. MATLAB's indexed store of host data into a gpuArray uploads it; CuPy
    refuses a host array in a slice store, so the sequence uploads the answer first. The stand-in computes in NumPy, so
    the trace must equal the host trace exactly, and the stack the third pulse is handed must be on the device."""

    @pytest.mark.parametrize('enable', [[], ['paranoia']], ids=['default', 'paranoia'])
    def test_the_device_trace_is_the_host_trace(self, monkeypatch, enable):
        host_trace = run_deer(enable)
        install_device_backend(monkeypatch)
        stepped = []
        device_stepper = device_step(hard_module.step)

        def recording_step(spin_system, L, rho, time_step):
            stepped.append(rho)
            return device_stepper(spin_system, L, rho, time_step)

        monkeypatch.setattr(hard_module, 'step', recording_step)
        device_trace = run_deer(enable)
        assert np.array_equal(np.asarray(to_host(device_trace)), host_trace)
        assert isinstance(stepped[-1], DeviceArray)
