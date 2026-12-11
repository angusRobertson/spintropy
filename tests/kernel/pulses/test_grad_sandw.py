"""Tests for kernel/pulses/grad_sandw.py: the auxiliary state of a sparse rho or state stack.

MATLAB's aux_rho=[0*rho; rho] works whichever way evolution() left rho. numpy's
zeros_like and concatenate do not take a scipy sparse matrix, and evolution()
leaves rho sparse when clean-up is disabled, or when a large stack is sparse enough.

The answer has a closed form on one spin's L+ with P the unit matrix: the phases
of the two gradients add, and the sample integral over [-1/2, 1/2] is
sin(phi/2)/(phi/2) of the state with phi = phi_1 + phi_2. Opposite gradients
therefore refocus exactly.

Coverage: SCOPE31-PARTIAL. This pins the auxiliary state and the sample integral.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, grad_sandw, spin, state

S_LEN = 1.0
G_DURS = np.array([1e-3, 1e-3])
S_FACS = np.array([1.0, 1.0])

# What grad_sandw.m returned for the inputs below, MATLAB R2025b: the proton's and the carbon's element
MATLAB_PROTON_ELEMENT = -3.303021632904415e-02
MATLAB_CARBON_ELEMENT = 2.648252225747807e-01


def proton_carbon(disable=()):
    """A proton and a carbon, whose gradient phases are tens of radians."""
    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush', 'disable': list(disable)},
        {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 100.0], [None, None]]}},
    )
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def full(matrix) -> np.ndarray:
    """A dense array from a sparse or a dense one."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def factor(isotope, g_amps) -> float:
    """sin(phi/2)/(phi/2) for one isotope under this gradient pair."""
    _, gamma, _ = spin(isotope)
    phi = 1e-4 * (g_amps[0] + g_amps[1]) * S_LEN * G_DURS[0] * abs(gamma)
    return float(np.sinc(phi / (2 * np.pi)))


def run_sandwich(spin_system, rho, g_amps):
    """A sandwich with a zero Liouvillian and P the unit matrix."""
    dim = spin_system['bas']['basis'].shape[0]
    zero_liouvillian = sps.csc_matrix((dim, dim))
    unit_propagator = sps.eye(dim, format='csc')
    return grad_sandw(spin_system, zero_liouvillian, rho, unit_propagator, g_amps, S_LEN, G_DURS, S_FACS)


def test_a_sparse_state_gives_the_number_of_the_dot_m_and_stays_sparse():
    """Clean-up disabled, so the state reaches grad_sandw sparse."""

    spin_system = proton_carbon(disable=['clean-up'])
    rho = state(spin_system, 'L+', '1H')
    assert sps.issparse(rho), 'the fixture no longer reaches the sparse path'
    g_amps = np.array([1.0, 0.5])

    answer = run_sandwich(spin_system, rho, g_amps)

    assert sps.issparse(answer)
    answer_full = full(answer).ravel()
    assert abs(answer_full[np.argmax(np.abs(answer_full))] - MATLAB_PROTON_ELEMENT) < 1e-12
    assert np.max(np.abs(answer_full - factor('1H', g_amps) * full(rho).ravel())) < 1e-12


def test_a_sparse_stack_keeps_its_columns_apart():
    """The stack the register's route reaches: each column gets its own isotope's factor, as in the .m."""

    spin_system = proton_carbon(disable=['clean-up'])
    proton = sps.csc_matrix(state(spin_system, 'L+', '1H'))
    carbon = 2 * sps.csc_matrix(state(spin_system, 'L+', '13C'))
    stack = sps.hstack([proton, carbon], format='csc')
    g_amps = np.array([1.0, 0.5])

    answer = run_sandwich(spin_system, stack, g_amps)

    assert sps.issparse(answer)
    answer_full = full(answer)
    assert answer_full.shape == (stack.shape[0], 2)
    assert np.max(np.abs(answer_full[:, 0] - factor('1H', g_amps) * full(proton).ravel())) < 1e-12
    assert np.max(np.abs(answer_full[:, 1] - factor('13C', g_amps) * full(carbon).ravel())) < 1e-12
    carbon_column = answer_full[:, 1]
    assert abs(carbon_column[np.argmax(np.abs(carbon_column))] - MATLAB_CARBON_ELEMENT) < 1e-12


def test_opposite_gradients_refocus_a_sparse_state():
    """phi_1 + phi_2 = 0, so the sample integral is the state itself."""

    spin_system = proton_carbon(disable=['clean-up'])
    rho = state(spin_system, 'L+', '1H')

    answer = run_sandwich(spin_system, rho, np.array([1.0, -1.0]))

    assert np.max(np.abs(full(answer) - full(rho))) < 1e-10


def test_a_dense_state_still_gives_what_it_gave():
    """The dense path gives the same closed form."""

    spin_system = proton_carbon()
    dim = spin_system['bas']['basis'].shape[0]
    rho = full(state(spin_system, 'L+', '1H'))
    g_amps = np.array([1.0, 0.5])

    answer = grad_sandw(spin_system, np.zeros((dim, dim)), rho, np.eye(dim), g_amps, S_LEN, G_DURS, S_FACS)

    assert np.max(np.abs(full(answer).ravel() - factor('1H', g_amps) * rho.ravel())) < 1e-10
