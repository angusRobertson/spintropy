"""Tests for kernel/pulses/grad_pulse.py: the auxiliary state of a sparse rho.

MATLAB's aux_rho=[0*rho; rho] works whichever way evolution() left rho. numpy's
zeros_like and concatenate do not take a scipy sparse matrix, and evolution()
leaves rho sparse when clean-up is disabled, or when the state is all zero.

The answer has a closed form on one spin's L+: the sample integral of a linear
gradient's phase over [-1/2, 1/2] is sin(phi/2)/(phi/2) of the state.

Coverage: SCOPE31-PARTIAL. This pins the auxiliary state and the sample integral.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, grad_pulse, spin, state

G_AMP = 4.0
S_LEN = 0.12
G_DUR = 1.5e-4
S_FAC = 0.8

# What grad_pulse.m returned for the sparse input below, MATLAB R2025b
MATLAB_ELEMENT = -6.391959298892410e-01


def proton_carbon(disable=()):
    """A proton and a carbon, whose gradient phases are small numbers of radians."""
    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush', 'disable': list(disable)},
        {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 100.0], [None, None]]}},
    )
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def full(matrix) -> np.ndarray:
    """A dense array from a sparse or a dense one."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def proton_factor() -> float:
    """sin(phi/2)/(phi/2) for the proton under this gradient."""
    _, gamma_1h, _ = spin('1H')
    phi = 1e-4 * S_FAC * G_AMP * S_LEN * G_DUR * abs(gamma_1h)
    return float(np.sin(phi / 2) / (phi / 2))


def test_a_sparse_state_gives_the_number_of_the_dot_m_and_stays_sparse():
    """Clean-up disabled, so the state reaches grad_pulse sparse."""

    spin_system = proton_carbon(disable=['clean-up'])
    dim = spin_system['bas']['basis'].shape[0]
    rho = state(spin_system, 'L+', '1H')
    assert sps.issparse(rho), 'the fixture no longer reaches the sparse path'

    answer = grad_pulse(spin_system, sps.csc_matrix((dim, dim)), rho, G_AMP, S_LEN, G_DUR, S_FAC)

    assert sps.issparse(answer)
    assert answer.shape == (dim, 1)
    answer_full = full(answer).ravel()
    assert abs(answer_full[np.argmax(np.abs(answer_full))] - MATLAB_ELEMENT) < 1e-12
    assert np.max(np.abs(answer_full - proton_factor() * full(rho).ravel())) < 1e-12


def test_a_zero_sparse_state_gives_zero_as_the_dot_m_does():
    """Default tolerances: an all-zero state stays sparse through evolution(), and reaches grad_pulse sparse."""

    spin_system = proton_carbon()
    dim = spin_system['bas']['basis'].shape[0]

    answer = grad_pulse(spin_system, sps.csc_matrix((dim, dim)), sps.csc_matrix((dim, 1)), G_AMP, S_LEN, G_DUR, S_FAC)

    assert sps.issparse(answer)
    assert answer.shape == (dim, 1)
    assert answer.nnz == 0


def test_a_dense_state_still_gives_what_it_gave():
    """The dense path gives the closed form and the same answer as the sparse one."""

    spin_system = proton_carbon()
    dim = spin_system['bas']['basis'].shape[0]
    rho = full(state(spin_system, 'L+', '1H'))

    answer = grad_pulse(spin_system, sps.csc_matrix((dim, dim)), rho, G_AMP, S_LEN, G_DUR, S_FAC)

    assert np.max(np.abs(full(answer).ravel() - proton_factor() * rho.ravel())) < 1e-10


def test_a_non_commuting_liouvillian_is_still_refused():
    """The applicability check of the .m comes first, whatever the state's storage."""

    spin_system = proton_carbon(disable=['clean-up'])
    dim = spin_system['bas']['basis'].shape[0]
    rho = state(spin_system, 'L+', '1H')
    bad_liouvillian = sps.csc_matrix(np.diag(np.ones(dim - 1), 1), dtype=complex)

    with pytest.raises(ValueError, match='does not commute'):
        grad_pulse(spin_system, bad_liouvillian, rho, G_AMP, S_LEN, G_DUR, S_FAC)
