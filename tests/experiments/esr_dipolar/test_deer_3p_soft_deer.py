"""Tests for experiments/esr_dipolar/deer_3p_soft_deer.py: a sparse refocus answer goes into the full stack.

The stack after the second pulse is full, because shaped_pulse_af folds it back
full. evolution()'s 'refocus' output can still come back sparse, and MATLAB's
rho_stack(:,end:-1:1)=... takes that where numpy's slice assignment does not.

Coverage: SCOPE31-PARTIAL. This pins that one assignment.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.experiments.esr_dipolar.deer_3p_soft_deer as soft_module
from spintropy import assume, basis, create, deer_3p_soft_deer, hamiltonian, state

# What deer_3p_soft_deer.m returned for the paranoid input below, MATLAB R2025b: first and last echoes
MATLAB_FIRST_ECHO = np.array(
    [
        -1.535692198673246e-02 + 3.503997925078679e-03j,
        -1.742779337366744e-02 + 1.293113831516890e-02j,
        -8.939130597902994e-03 + 1.764775525206622e-02j,
        -1.791889098462257e-03 + 1.094774690577322e-02j,
        -5.858093640305528e-03 + 2.158135741576506e-03j,
        -1.519364603272531e-02 + 3.387140251973682e-03j,
        -1.657817991516625e-02 + 1.255975657998349e-02j,
        -8.095770061175452e-03 + 1.655238694091590e-02j,
        -1.594613151052780e-03 + 9.705448837421240e-03j,
        -5.891274051615432e-03 + 1.552695148940264e-03j,
        -1.457074023906572e-02 + 3.202245098789330e-03j,
    ]
)
MATLAB_LAST_ECHO = np.array(
    [
        -6.528710695131426e-03 - 1.066564802168695e-02j,
        5.787572812072165e-03 - 1.665980394809675e-03j,
        1.778890343076998e-02 - 1.050064057364472e-02j,
        1.281827529058962e-02 - 2.427097051820706e-02j,
        -1.809907858042454e-03 - 2.345889041727832e-02j,
        -5.530687720618476e-03 - 9.262288756943352e-03j,
        6.533643451184208e-03 - 1.423463176535387e-03j,
        1.721201525754765e-02 - 1.029721686454170e-02j,
        1.175931529310674e-02 - 2.274850764670774e-02j,
        -1.775391689319636e-03 - 2.110037536745038e-02j,
        -4.464629333880357e-03 - 7.766592003842415e-03j,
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
        'pulse_rnk': [2, 2, 2],
        'pulse_dur': [20e-9, 50e-9, 40e-9],
        'pulse_phi': [np.pi / 2, np.pi / 2, np.pi / 2],
        'pulse_pwr': 2 * np.pi * np.array([8e6, 8e6, 8e6]),
        'pulse_frq': [9.2e9, 9.4e9, 9.2e9],
        'echo_time': 100e-9,
        'echo_npts': 10,
        'p1_p3_gap': 1e-6,
        'p2_nsteps': 5,
    }
    return deer_3p_soft_deer(spin_system, parameters, H, zero, zero)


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
