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
        -8.854827466148126e-03 - 9.210683989696843e-03j,
        -1.536790226085088e-02 - 5.164823599440148e-03j,
        -1.320181314288747e-02 + 2.136950694433926e-03j,
        -5.278338986870690e-03 + 2.041590265618949e-03j,
        -2.764121039497945e-03 - 5.815813477107044e-03j,
        -9.349482980402354e-03 - 1.076782939353813e-02j,
        -1.585322780024917e-02 - 6.071709903477978e-03j,
        -1.304427831139012e-02 + 1.442469685792149e-03j,
        -4.743145821683583e-03 + 8.598750899021408e-04j,
        -2.576350353934342e-03 - 7.396360651710095e-03j,
        -9.594830635562192e-03 - 1.203865086052913e-02j,
    ]
)
MATLAB_LAST_ECHO = np.array(
    [
        -9.645962674893586e-04 - 8.950628088794318e-03j,
        -1.109885943637132e-02 - 9.724028889896973e-03j,
        -1.477830314565815e-02 - 1.692383509816660e-04j,
        -6.405266083773049e-03 + 6.244330598458914e-03j,
        2.577224541272373e-03 - 3.610176241517502e-05j,
        -6.089569218360267e-04 - 1.075698197286027e-02j,
        -1.180109949644366e-02 - 1.098544485054777e-02j,
        -1.522918652632718e-02 - 2.529647131236179e-04j,
        -5.678775203522459e-03 + 6.275581719908772e-03j,
        3.720433205277516e-03 - 1.025709337397329e-03j,
        -3.046412621457136e-04 - 1.234117240395255e-02j,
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
