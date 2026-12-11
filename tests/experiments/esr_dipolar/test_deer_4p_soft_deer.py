"""Tests for experiments/esr_dipolar/deer_4p_soft_deer.py: a sparse refocus answer goes into the full stack.

The stack after the third pulse is full, because shaped_pulse_af folds it back
full. evolution()'s 'refocus' output can still come back sparse, and MATLAB's
rho(:,end:-1:1)=... takes that where numpy's slice assignment does not.

Coverage: SCOPE31-PARTIAL. This pins that one assignment.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.experiments.esr_dipolar.deer_4p_soft_deer as soft_module
from spintropy import assume, basis, create, deer_4p_soft_deer, hamiltonian, state

# What deer_4p_soft_deer.m returned for the paranoid input below, MATLAB R2025b: first and last echoes
MATLAB_FIRST_ECHO = np.array(
    [
        -8.854842683148055e-03 - 9.210674670003314e-03j,
        -1.536791165096661e-02 - 5.164807734409718e-03j,
        -1.320181498132224e-02 + 2.136961776967888e-03j,
        -5.278344146903961e-03 + 2.041591890929091e-03j,
        -2.764137030312239e-03 - 5.815811664616768e-03j,
        -9.349502137213563e-03 - 1.076781733803928e-02j,
        -1.585323802043433e-02 - 6.071692562369876e-03j,
        -1.304428124901798e-02 + 1.442478922634843e-03j,
        -4.743155218772533e-03 + 8.598742376151776e-04j,
        -2.576371905954950e-03 - 7.396358485031077e-03j,
        -9.594852880368909e-03 - 1.203863642974038e-02j,
    ]
)
MATLAB_LAST_ECHO = np.array(
    [
        -9.645832249421983e-04 - 8.950613248972172e-03j,
        -1.109884433478480e-02 - 9.724019643890153e-03j,
        -1.477829351590925e-02 - 1.692331718497163e-04j,
        -6.405262995835070e-03 + 6.244340062985850e-03j,
        2.577229360822239e-03 - 3.608403798627995e-05j,
        -6.089434646721131e-04 - 1.075696317210507e-02j,
        -1.180108243971918e-02 - 1.098543447189134e-02j,
        -1.522917721372078e-02 - 2.529607825322981e-04j,
        -5.678775335505440e-03 + 6.275591345876894e-03j,
        3.720435370339124e-03 - 1.025688379372367e-03j,
        -3.046273312108314e-04 - 1.234115016072319e-02j,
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
        'spins': ['E'],
        'rho0': state(spin_system, 'Lz', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'method': 'expm',
        'offset': -4e8,
        'pulse_rnk': [2, 2, 2, 2],
        'pulse_dur': [20e-9, 50e-9, 40e-9, 50e-9],
        'pulse_phi': [np.pi / 2, np.pi / 2, np.pi / 2, np.pi / 2],
        'pulse_pwr': 2 * np.pi * np.array([8e6, 8e6, 8e6, 8e6]),
        'pulse_frq': [9.2e9, 9.4e9, 9.2e9, 9.4e9],
        'echo_time': 100e-9,
        'echo_npts': 10,
        'p1_p2_gap': 2e-7,
        'p2_p4_gap': 1e-6,
        'p3_nsteps': 5,
    }
    return deer_4p_soft_deer(spin_system, parameters, H, zero, zero)


def test_the_paranoid_input_gives_the_echoes_of_the_dot_m(monkeypatch):
    """Under paranoia both the trajectory and the refocus answer come back sparse, and the full stack takes them."""

    real_evolution = soft_module.evolution
    sparse_outputs = []

    def recording_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        answer = real_evolution(spin_system, L, coil, rho, timestep, nsteps, output)
        if sps.issparse(answer):
            sparse_outputs.append(output)
        return answer

    monkeypatch.setattr(soft_module, 'evolution', recording_evolution)
    echo_stack = run_deer(['paranoia'])

    assert {'trajectory', 'refocus'} <= set(sparse_outputs), 'the fixture no longer reaches the sparse paths'
    assert echo_stack.shape == (11, 6)
    assert np.max(np.abs(echo_stack[:, 0] - MATLAB_FIRST_ECHO)) < 1e-12
    assert np.max(np.abs(echo_stack[:, 5] - MATLAB_LAST_ECHO)) < 1e-12


def test_a_sparse_refocus_answer_changes_no_number(monkeypatch):
    """The same run with only the refocus answer made sparse gives the same echoes, to the last bit."""

    plain_stack = run_deer([])
    real_evolution = soft_module.evolution
    seen_outputs = []

    def sparse_refocus(spin_system, L, coil, rho, timestep, nsteps, output):
        answer = real_evolution(spin_system, L, coil, rho, timestep, nsteps, output)
        seen_outputs.append(output)
        return sps.csc_matrix(answer) if output == 'refocus' else answer

    monkeypatch.setattr(soft_module, 'evolution', sparse_refocus)
    sparse_stack = run_deer([])

    assert 'refocus' in seen_outputs
    assert np.array_equal(sparse_stack, plain_stack)


def test_the_default_tolerances_still_give_the_same_physics():
    """An input that has always worked: default tolerances agree with the paranoid answer of the .m."""

    echo_stack = run_deer([])

    assert np.max(np.abs(echo_stack[:, 0] - MATLAB_FIRST_ECHO)) < 1e-6
    assert np.max(np.abs(echo_stack[:, 5] - MATLAB_LAST_ECHO)) < 1e-6


if __name__ == '__main__':
    pytest.main([__file__])
