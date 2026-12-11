"""
Tests dynamic propagation front-end kernels on tiny systems. Syntax:

    test_dynamic_propagation_frontends()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises propagator(), step(), evolution(), krylov(), and
reduce() against direct finite-dimensional propagation references.

Translated from test_dynamic_propagation_frontends.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import assume, evolution, krylov, operator, pauli, propagator, reduce, state, step, num2str
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_propagation_frontends():
    """propagation front ends must match direct finite-dimensional references."""

    # Check scaled Taylor propagator and step() branches
    local_test_propagator_step()

    # Check evolution() output modes against explicit propagator products
    local_test_evolution()

    # Check direct krylov() output modes against step() references
    local_test_krylov()

    # Check reduce() projector invariants and blanket-disable branch
    local_test_reduce()


def local_test_propagator_step():
    """Check scaled Taylor propagator and step() branches."""

    # Build a one-spin Liouville-space system and force Taylor propagation
    spin_system = local_liouville_system()
    spin_system['tols']['small_matrix'] = 2
    L = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H') + 0.25 * state(spin_system, 'Ly', '1H')
    dt = 2.5e-4

    # Compare propagator() against direct matrix exponentiation
    P_obs = propagator(spin_system, L, dt)
    P_ref = sla.expm((-1j * L * dt).toarray())
    test_close(
        'propagator Taylor branch',
        P_obs,
        P_ref,
        1e-10,
        1e-10,
        'propagator() must reproduce expm() to the configured sparse chop tolerance',
    )

    # Compare numeric step() against the same propagator action
    rho_ref = P_ref @ rho
    rho_obs = step(spin_system, L, rho, dt)
    test_close(
        'step numeric Liouville branch',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'step() must propagate Liouville-space vectors with the Spinach sign convention',
    )

    # Check the zero-time shortcut
    rho_obs = step(spin_system, L, rho, 0)
    test_close(
        'step zero-time branch',
        rho_obs,
        rho,
        1e-14,
        1e-14,
        'step() must return the input state unchanged for a zero time step',
    )

    # Check two-point and three-point quadrature paths in the constant limit
    rho_obs = step(spin_system, [L, L], rho, dt)
    test_close(
        'step two-point constant branch',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'step() two-point quadrature must reduce to the constant-generator result',
    )
    rho_obs = step(spin_system, [L, L, L], rho, dt)
    test_close(
        'step three-point constant branch',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'step() three-point quadrature must reduce to the constant-generator result',
    )

    # Check the state-dependent generator dispatch with a constant callback
    rho_obs = step(spin_system, [lambda time, state: L, 0.0, 'PWCL'], rho, dt)
    test_close(
        'step function-handle branch',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'step() must route state-dependent generator callbacks through iserstep()',
    )

    # Check the Hilbert-space commutator-series branch against unitary evolution
    spin_system = local_hilbert_system()
    spin_system['tols']['small_matrix'] = 1
    S = pauli(2)
    H = 2 * np.pi * 123 * S['z']
    rho_h = S['x'] + 0.25 * S['y']
    P = sla.expm((-1j * H * dt).toarray())
    rho_ref = P @ rho_h @ P.conj().T
    rho_obs = step(spin_system, H, rho_h, dt)
    test_close(
        'step Hilbert commutator branch',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'step() must propagate Hilbert-space density matrices by unitary similarity',
    )


def local_test_evolution():
    """Check evolution() output modes against explicit propagator products."""

    # Build a one-spin Liouville-space system with trajectory reduction disabled
    spin_system = local_liouville_system()
    spin_system['sys']['disable'] = sorted(set(spin_system['sys']['disable']) | {'trajlevel'})
    L = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H') + 0.25 * state(spin_system, 'Ly', '1H')
    coil_x = state(spin_system, 'Lx', '1H')
    coil_y = state(spin_system, 'Ly', '1H')
    dt = 2.5e-4
    nsteps = 3
    P = propagator(spin_system, L, dt)
    traj_ref = np.hstack(
        [
            rho.toarray(),
            P @ rho,
            np.linalg.matrix_power(P, 2) @ rho,
            np.linalg.matrix_power(P, 3) @ rho,
        ]
    )

    # Check final-state evolution
    rho_obs = evolution(spin_system, L, None, rho, dt, nsteps, 'final')
    test_close(
        'evolution final output',
        rho_obs,
        traj_ref[:, [-1]],
        1e-12,
        1e-12,
        'evolution() final mode must match repeated propagator action',
    )

    # Check trajectory evolution
    traj_obs = evolution(spin_system, L, None, rho, dt, nsteps, 'trajectory')
    test_close(
        'evolution trajectory output',
        traj_obs,
        traj_ref,
        1e-12,
        1e-12,
        'evolution() trajectory mode must return every propagated state vector',
    )

    # Check single-channel observable evolution
    fid_obs = evolution(spin_system, L, coil_x, rho, dt, nsteps, 'observable')
    fid_ref = coil_x.conj().T @ traj_ref
    test_close(
        'evolution observable output',
        fid_obs,
        fid_ref.T.ravel(),
        1e-12,
        1e-12,
        'evolution() observable mode must detect every trajectory point',
    )

    # Check multichannel observable evolution
    fid_obs = evolution(spin_system, L, sps.hstack([coil_x, coil_y]), rho, dt, nsteps, 'multichannel')
    fid_ref = sps.vstack([coil_x.conj().T, coil_y.conj().T]) @ traj_ref
    test_close(
        'evolution multichannel output',
        fid_obs,
        fid_ref,
        1e-12,
        1e-12,
        'evolution() multichannel mode must detect every coil row separately',
    )

    # Check refocusing evolution over a stack of initial states
    rho_stack = sps.hstack([rho, 2 * rho, 3 * rho])
    rho_ref = np.hstack(
        [
            rho_stack[:, 0].toarray(),
            P @ rho_stack[:, 1],
            np.linalg.matrix_power(P, 2) @ rho_stack[:, 2],
        ]
    )
    rho_obs = evolution(spin_system, L, None, rho_stack, dt, 2, 'refocus')
    test_close(
        'evolution refocus output',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'evolution() refocus mode must propagate the nth stack member for n-1 steps',
    )

    # Check total integral mode with a scalar damping generator
    L_decay = -1j * sps.eye(L.shape[0], format='csc')
    total_obs = evolution(spin_system, L_decay, coil_x, rho, dt, nsteps, 'total')
    total_ref = np.real(coil_x.conj().T @ rho)
    test_close(
        'evolution total output',
        total_obs,
        total_ref,
        1e-12,
        1e-12,
        'evolution() total mode must compute the infinite-time damped observable integral',
    )


def local_test_krylov():
    """Check direct krylov() output modes against step() references."""

    # Build a one-spin Liouville-space system for direct Krylov propagation
    spin_system = local_liouville_system()
    L = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H') + 0.25 * state(spin_system, 'Ly', '1H')
    coil_x = state(spin_system, 'Lx', '1H')
    coil_y = state(spin_system, 'Ly', '1H')
    dt = 2.5e-4
    nsteps = 3
    P = propagator(spin_system, L, dt)
    traj_ref = np.hstack(
        [
            rho.toarray(),
            P @ rho,
            np.linalg.matrix_power(P, 2) @ rho,
            np.linalg.matrix_power(P, 3) @ rho,
        ]
    )

    # Check final and trajectory Krylov modes
    rho_obs = krylov(spin_system, L, None, rho, dt, nsteps, 'final')
    test_close(
        'krylov final output',
        rho_obs,
        traj_ref[:, [-1]],
        1e-12,
        1e-12,
        'krylov() final mode must match repeated step() propagation',
    )
    traj_obs = krylov(spin_system, L, None, rho, dt, nsteps, 'trajectory')
    test_close(
        'krylov trajectory output',
        traj_obs,
        traj_ref,
        1e-12,
        1e-12,
        'krylov() trajectory mode must return every propagated state vector',
    )

    # Check observable and multichannel Krylov modes
    fid_obs = krylov(spin_system, L, coil_x, rho, dt, nsteps, 'observable')
    fid_ref = coil_x.conj().T @ traj_ref
    test_close(
        'krylov observable output',
        fid_obs,
        fid_ref.T,
        1e-12,
        1e-12,
        'krylov() observable mode must detect every trajectory point',
    )
    fid_obs = krylov(spin_system, L, sps.hstack([coil_x, coil_y]), rho, dt, nsteps, 'multichannel')
    fid_ref = sps.vstack([coil_x.conj().T, coil_y.conj().T]) @ traj_ref
    test_close(
        'krylov multichannel output',
        fid_obs,
        fid_ref,
        1e-12,
        1e-12,
        'krylov() multichannel mode must detect every coil row separately',
    )

    # Check refocus Krylov mode over a stack of initial states
    rho_stack = sps.hstack([rho, 2 * rho, 3 * rho])
    rho_ref = np.hstack(
        [
            rho_stack[:, 0].toarray(),
            P @ rho_stack[:, 1],
            np.linalg.matrix_power(P, 2) @ rho_stack[:, 2],
        ]
    )
    rho_obs = krylov(spin_system, L, None, rho_stack, dt, None, 'refocus')
    test_close(
        'krylov refocus output',
        rho_obs,
        rho_ref,
        1e-12,
        1e-12,
        'krylov() refocus mode must propagate the nth stack member for n-1 steps',
    )


def local_test_reduce():
    """Check reduce() projector invariants and blanket-disable branch."""

    # Build a one-spin Liouville-space system for projector checks
    spin_system = local_liouville_system()
    L = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H')
    projectors = reduce(spin_system, L, rho)

    # Check that every returned projector has orthonormal columns
    # DIV: 9d380456a4250bd82516d8
    for n in range(len(projectors)):
        P = projectors[n]
        test_close(
            'reduce projector orthogonality ' + num2str(n + 1),
            local_mtimes(local_ctranspose(P), P),
            sps.eye(local_size(P, 2), format='csc'),
            1e-14,
            1e-14,
            'reduce() projectors must be column-orthonormal',
        )

    # Check that the active initial state is preserved by all projectors together
    rho_rec = sps.csc_matrix((rho.shape[0], 1))
    for n in range(len(projectors)):
        P = projectors[n]
        rho_rec = rho_rec + local_mtimes(P, local_mtimes(local_ctranspose(P), rho))
    test_close(
        'reduce state preservation',
        rho_rec,
        rho,
        1e-14,
        1e-14,
        'reduce() must retain the source state in the projected subspaces',
    )

    # Check the blanket trajectory-level disable branch
    spin_system['sys']['disable'] = sorted(set(spin_system['sys']['disable']) | {'trajlevel'})
    projectors = reduce(spin_system, L, rho)
    test_true(
        'reduce trajlevel disable branch',
        len(projectors) == 1 and np.isscalar(projectors[0]) and projectors[0] == 1,
        'reduce() must return the scalar identity when trajectory-level reduction is disabled',
    )


def local_is_scalar(value: object) -> bool:
    """True for a bare number, which MATLAB holds as a 1x1 matrix."""

    # A sparse matrix is never a bare number, whatever its size
    return not sps.issparse(value) and np.ndim(value) == 0


def local_mtimes(first: Any, second: Any) -> Any:
    """MATLAB's * for the operands reduce() returns and the test forms.

    A bare-number operand scales the other, as MATLAB's 1x1 matrix does, and
    the product of two bare numbers is a 1x1 matrix; two matrices multiply.
    """

    # Two bare numbers make a 1x1 matrix
    if local_is_scalar(first) and local_is_scalar(second):
        return np.array([[first * second]])

    # A bare number scales a matrix
    if local_is_scalar(first) or local_is_scalar(second):
        return first * second

    # Two matrices multiply
    return first @ second


def local_ctranspose(value: Any) -> Any:
    """MATLAB's ': the conjugate of a bare number, the conjugate transpose of a matrix."""

    # A bare number has no transpose
    if local_is_scalar(value):
        return np.conj(value)

    # A matrix is transposed and conjugated
    return value.conj().T


def local_size(value: Any, dim: int) -> int:
    """MATLAB's size(value,dim) for dim 1 or 2: 1 for a bare number."""

    # A bare number is 1x1
    if local_is_scalar(value):
        return 1

    # A matrix has its own extents
    return int(value.shape[dim - 1])


def local_liouville_system():
    """Build the common one-spin spherical-tensor Liouville-space system."""

    # Build the common one-spin spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    spin_system = assume(spin_system, 'nmr')

    return spin_system


def local_hilbert_system():
    """Build the common one-spin Hilbert-space system."""

    # Build the common one-spin Hilbert-space system
    sys = {}
    sys['magnet'] = 0.0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system
