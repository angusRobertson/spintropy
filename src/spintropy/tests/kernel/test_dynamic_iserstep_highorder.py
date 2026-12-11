"""
Tests nonlinear high-order iserstep branches. Syntax:

    test_dynamic_iserstep_highorder()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks zero-step handling, nonlinear generator execution, and
agreement of high-order Lie and RKMK branches against a refined DP8
reference on a compact Hilbert-space problem. Additional LG4A checks
cover constant and commuting fields, fourth-order convergence in a
rotating field, and a genuinely nonlinear density-matrix flow against
independently refined ODE references.

Translated from test_dynamic_iserstep_highorder.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import scipy.integrate as spi
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import iserstep, num2str, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_iserstep_highorder():
    """high-order Lie and RKMK solvers must execute nonlinear generators while preserving density-matrix invariants."""

    # Build a one-proton Hilbert-space spin system
    spin_system = local_hilb_system()
    S = pauli(2)
    Sx = S['x']
    Sy = S['y']
    Sz = S['z']

    # Build a Hermitian density matrix with non-zero coherences
    rho = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]])

    # Define a mildly nonlinear, non-commuting Hamiltonian field
    H0 = 0.31 * Sx + 0.17 * Sz
    H1 = -0.23 * Sy + 0.05 * Sx
    H2 = 0.11 * Sx - 0.07 * Sz
    Lfun = lambda t, state: H0 + np.sin(4 * t) * H1 + 0.2 * np.real(_trace(Sz @ state)) * H2
    dt = 5e-3

    # Check the explicit zero-time shortcut in LG4A
    rho_zero = iserstep(spin_system, [Lfun, 0, 'LG4A'], rho, 0)
    test_close(
        'iserstep LG4A zero step',
        rho_zero,
        rho,
        1e-15,
        1e-15,
        'the LG4A branch must return the input state for a zero time step',
    )

    # Build a refined DP8 reference using two half steps
    rho_ref = iserstep(spin_system, [Lfun, 0, 'RKMK-DP8'], rho, dt / 2)
    rho_ref = iserstep(spin_system, [Lfun, dt / 2, 'RKMK-DP8'], rho_ref, dt / 2)

    # Exercise nonlinear high-order branches against the refined reference
    methods = ['LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8', 'RKMK-RKF45']
    tolerances = np.array([5e-8, 5e-8, 5e-9, 5e-10, 5e-9])
    for n in range(len(methods)):
        # Take one nonlinear Lie step with this method
        rho_obs = iserstep(spin_system, [Lfun, 0, methods[n]], rho, dt)

        # Compare to the refined high-order reference
        test_close(
            'iserstep nonlinear ' + methods[n],
            rho_obs,
            rho_ref,
            tolerances[n],
            tolerances[n],
            'nonlinear high-order branches agree with a refined DP8 reference on a short time step',
        )

        # Check density-matrix invariants preserved by unitary propagation
        test_close(
            'iserstep trace ' + methods[n],
            _trace(rho_obs),
            _trace(rho),
            1e-12,
            1e-12,
            'unitary Hamiltonian propagation preserves the density-matrix trace',
        )
        test_close(
            'iserstep Hermiticity ' + methods[n],
            rho_obs,
            rho_obs.conj().T,
            1e-12,
            1e-12,
            'unitary Hamiltonian propagation preserves Hermiticity',
        )

    # Check the constant-generator limit against exact density conjugation
    constant_fun = lambda t, state: H0
    rho_const = iserstep(spin_system, [constant_fun, 0, 'LG4A'], rho, 0.2)
    P = sla.expm((-1j * 0.2 * H0).toarray())
    test_close(
        'LG4A constant generator',
        rho_const,
        P @ rho @ P.conj().T,
        1e-13,
        1e-13,
        'a constant Hamiltonian must give exact density conjugation',
    )

    # Check exact Simpson phase and trace for a commuting quadratic field
    quadratic_fun = lambda t, state: (1 + t**2) * Sz
    rho_obs = rho
    for n in range(1, 9):
        rho_obs = iserstep(spin_system, [quadratic_fun, (n - 1) / 8, 'LG4A'], rho_obs, 1 / 8)
    P = sla.expm((-1j * (4 / 3) * Sz).toarray())
    test_close(
        'LG4A commuting quadratic',
        rho_obs,
        P @ rho @ P.conj().T,
        1e-12,
        1e-12,
        'the commuting quadratic field has an exact Simpson phase and no artificial damping',
    )

    # Specify a rotating noncommuting field with an exact frame solution
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    rotating_fun = lambda t, state: 0.8 * (np.cos(2.3 * t) * X + np.sin(2.3 * t) * Y) + 0.4 * Z
    P = sla.expm(-1j * 2.3 * Z) @ sla.expm(-1j * 2 * (0.8 * X + (0.4 - 2.3 / 2) * Z))
    rho_exact = P @ rho @ P.conj().T
    grid_sizes = np.array([16, 32, 64])
    rotating_errors = np.zeros(grid_sizes.shape)

    # Refine the same physical interval without projecting the density matrix
    for n in range(grid_sizes.size):
        # Integrate the rotating field over two seconds
        time_step = 2 / grid_sizes[n]
        rho_obs = rho
        for k in range(1, grid_sizes[n] + 1):
            rho_obs = iserstep(spin_system, [rotating_fun, (k - 1) * time_step, 'LG4A'], rho_obs, time_step)
        rotating_errors[n] = np.linalg.norm(rho_obs - rho_exact, 'fro')

    rotating_orders = np.log2(rotating_errors[:-1] / rotating_errors[1:])
    test_close(
        'LG4A rotating field order',
        rotating_orders,
        4 * np.ones(2),
        0.05,
        0,
        'a noncommuting prescribed field must exhibit fourth-order global convergence',
    )

    # Build independent references for a genuinely state-dependent Hamiltonian
    nonlinear_fun = lambda t, state: 0.7 * X + 0.2 * np.cos(0.9 * t) * Y + (0.3 + 0.6 * np.real(_trace(Z @ state))) * Z
    # DIV: 2256915de807fdad86ae3c
    ref_loose = _adams_endpoint(nonlin_density_rhs, [0, 1.5], rho.flatten(order='F'), 1e-11, 1e-12)
    ref_tight = _adams_endpoint(nonlin_density_rhs, [0, 1.5], rho.flatten(order='F'), 2.5e-14, 2.5e-15)
    ref_other = _runge_kutta_endpoint(nonlin_density_rhs, [0, 1.5], rho.flatten(order='F'), 2.5e-14, 2.5e-15)
    rho_ref = ref_tight.reshape((2, 2), order='F')
    test_close(
        'LG4A nonlinear reference refinement',
        ref_loose,
        ref_tight,
        2e-10,
        0,
        'tightening the independent ODE reference must leave the final density matrix unchanged',
    )
    test_close(
        'LG4A independent nonlinear reference',
        ref_other,
        ref_tight,
        2e-12,
        0,
        'independent ODE methods must agree well below the measured LG4A errors',
    )
    nonlinear_errors = np.zeros(grid_sizes.shape)

    # Check full-interval nonlinear order and physical density invariants
    for n in range(grid_sizes.size):
        # Evaluate state feedback at every native LG4A stage
        time_step = 1.5 / grid_sizes[n]
        rho_obs = rho
        for k in range(1, grid_sizes[n] + 1):
            rho_obs = iserstep(spin_system, [nonlinear_fun, (k - 1) * time_step, 'LG4A'], rho_obs, time_step)
        nonlinear_errors[n] = np.linalg.norm(rho_obs - rho_ref, 'fro')
        test_close(
            'LG4A nonlinear trace ' + num2str(grid_sizes[n]),
            _trace(rho_obs),
            _trace(rho),
            1e-12,
            1e-12,
            'the nonlinear flow must preserve density-matrix trace',
        )
        # DIV: 5a89bba62e8c8ea28de037
        test_close(
            'LG4A nonlinear spectrum ' + num2str(grid_sizes[n]),
            np.sort(np.linalg.eigvals(rho_obs)),
            np.sort(np.linalg.eigvalsh(rho)),
            1e-12,
            1e-12,
            'unitary conjugation must preserve the density-matrix eigenvalues',
        )

    nonlinear_orders = np.log2(nonlinear_errors[:-1] / nonlinear_errors[1:])
    test_close(
        'LG4A nonlinear field order',
        nonlinear_orders,
        4 * np.ones(2),
        0.08,
        0,
        'a genuinely state-dependent Hamiltonian must exhibit fourth-order global convergence',
    )


def nonlin_density_rhs(time: float, rho_vector: np.ndarray) -> np.ndarray:
    """Independent density-matrix reference equation."""

    # Reconstruct the Hermitian mean-field Hamiltonian
    rho = rho_vector.reshape((2, 2), order='F')
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    H = 0.7 * X + 0.2 * np.cos(0.9 * time) * Y + (0.3 + 0.6 * np.real(np.trace(Z @ rho))) * Z

    # Integrate the commutator directly without exponentiating
    derivative = (-1j * (H @ rho - rho @ H)).reshape(4, order='F')

    return derivative


def local_hilb_system() -> dict:
    """Local quiet one-spin Hilbert-space test system."""

    # Specify the spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Specify a full Hilbert basis
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Build the quiet regression-test system
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def _adams_endpoint(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    interval: list[float],
    initial: np.ndarray,
    rel_tol: float,
    abs_tol: float,
) -> np.ndarray:
    """State at the end of the interval, by a variable-order Adams method in complex arithmetic."""

    # Set up the variable-order Adams integrator with the requested tolerances
    solver = spi.ode(rhs)
    solver.set_integrator('zvode', method='adams', rtol=rel_tol, atol=abs_tol)
    solver.set_initial_value(initial, interval[0])

    # Only the state at the end of the interval is compared
    return solver.integrate(interval[1])


def _runge_kutta_endpoint(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    interval: list[float],
    initial: np.ndarray,
    rel_tol: float,
    abs_tol: float,
) -> np.ndarray:
    """State at the end of the interval, by a high-order explicit Runge-Kutta pair."""

    # Integrate with the eighth-order pair at the requested tolerances
    solution = spi.solve_ivp(rhs, interval, initial, method='DOP853', rtol=rel_tol, atol=abs_tol)

    # Only the state at the end of the interval is compared
    return solution.y[:, -1]


def _trace(matrix: np.ndarray | sps.spmatrix) -> complex | np.number:
    """Sum of the main diagonal, for either a dense or a sparse square matrix."""

    # Sparse matrices have no np.trace, so sum the extracted diagonal
    if sps.issparse(matrix):
        return matrix.diagonal().sum()

    # Dense arrays go through numpy, with anything matrix-like normalised first
    return np.asarray(matrix).trace()
