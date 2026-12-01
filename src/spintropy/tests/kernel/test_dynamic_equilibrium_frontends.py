"""
Tests equilibrium and residual-order dynamic front-end kernels. Syntax:

    test_dynamic_equilibrium_frontends()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises thermalize(), steady(), and residual() on compact
Liouville-space systems with explicit fixed-point references.

Translated from test_dynamic_equilibrium_frontends.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, operator, propagator, residual, state, steady, thermalize, unit_state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_equilibrium_frontends():
    """thermalisation and steady-state helpers must produce explicit fixed points."""

    # Check IME and DiBari thermalisation branches
    local_test_thermalize()

    # Check Newton and squaring steady-state solvers
    local_test_steady()

    # Check weak residual-order tensor reduction
    local_test_residual()


def local_test_thermalize():
    """Check IME and DiBari thermalisation branches."""

    # Build a one-spin spherical-tensor Liouville-space system
    spin_system = local_liouville_system()
    dim = spin_system['bas']['basis'].shape[0]
    unit = unit_state(spin_system)
    R = -np.diag(np.concatenate((np.zeros(1), np.ones(dim - 1))))
    R = sps.csc_matrix(R)
    rho_eq = unit + 0.1 * state(spin_system, 'Lz', '1H')

    # Thermalise by the inhomogeneous master equation route
    R_ime = thermalize(spin_system, R, None, None, rho_eq, 'IME')
    test_close(
        'thermalize IME fixed point',
        R_ime @ rho_eq,
        np.zeros((dim, 1)),
        1e-14,
        1e-14,
        'thermalize() IME mode must make the requested equilibrium state stationary',
    )

    # Thermalise by the DiBari-Levitt route and compare to the defining product
    H_left = operator(spin_system, 'Lz', '1H', 'left')
    temperature = 300.0
    R_dibari = thermalize(spin_system, R, H_left, temperature, None, 'dibari')
    beta = spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * temperature)
    R_ref = R @ propagator(spin_system, H_left, 1j * beta)
    test_close(
        'thermalize DiBari product',
        R_dibari,
        R_ref,
        1e-14,
        1e-14,
        'thermalize() DiBari mode must multiply relaxation by the imaginary-time propagator',
    )


def local_test_steady():
    """Check Newton and squaring steady-state solvers."""

    # Build a one-spin spherical-tensor Liouville-space system
    spin_system = local_liouville_system()
    dim = spin_system['bas']['basis'].shape[0]

    # Construct a contractive affine propagator with a known fixed point
    # DIV: 34772abe572446bc81c33b
    rho_ss = np.zeros(dim)
    rho_ss[0] = 1.0
    rho_ss[1] = 0.20
    rho_ss[2] = -0.10
    rho_ss[3] = 0.05
    contract = np.diag([0.25, 0.50, 0.75])
    P = np.zeros((dim, dim))
    P[0, 0] = 1.0
    P[1:, 0] = (np.eye(dim - 1) - contract) @ rho_ss[1:]
    P[1:, 1:] = contract
    P = sps.csc_matrix(P)

    # Check that the constructed propagator has the intended steady state
    test_close(
        'steady constructed fixed point',
        P @ rho_ss,
        rho_ss,
        1e-14,
        1e-14,
        'the test propagator is contractive around the reference fixed point',
    )

    # Recover the fixed point by Newton iteration
    rho_obs = steady(spin_system, P, None, 'newton')
    test_close(
        'steady Newton solver',
        rho_obs,
        rho_ss,
        1e-12,
        1e-12,
        'steady() Newton mode must recover the fixed point of the propagator',
    )

    # Recover the fixed point by repeated squaring
    rho_obs = steady(spin_system, P, None, 'squaring')
    test_close(
        'steady squaring solver',
        rho_obs,
        rho_ss,
        1e-10,
        1e-10,
        'steady() squaring mode must converge to the same fixed point',
    )


def local_test_residual():
    """Check weak residual-order tensor reduction."""

    # Build a heteronuclear spin system with coordinates and weak order
    sys = {}
    sys['magnet'] = 5.9
    sys['isotopes'] = ['1H', '13C']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [5.0, 65.0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 140.0
    inter['coupling']['scalar'][1][1] = 0.0
    inter['coordinates'] = [np.array([0.0, 0.0, 0.0]), np.array([0.6, 0.7, 0.8])]
    inter['order_matrix'] = [np.diag([1e-3, 2e-3, -3e-3])]
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Store the original coupling tensor and apply residual ordering
    # DIV: dbc8f82fedeef4c3d3b1b5
    J_before = spin_system['inter']['coupling']['matrix'][0][1].copy()
    spin_system = residual(spin_system)
    J_after = spin_system['inter']['coupling']['matrix'][0][1]

    # Check isotropic trace preservation and axial residual tensor shape
    test_close(
        'residual coupling trace',
        np.trace(J_after),
        np.trace(J_before),
        1e-10,
        1e-12,
        'residual() must preserve the isotropic part of each coupling tensor',
    )
    test_close(
        'residual coupling xy degeneracy',
        J_after[0, 0],
        J_after[1, 1],
        1e-12,
        1e-12,
        'residual() must produce an axially symmetric residual tensor',
    )
    test_close(
        'residual coupling off-diagonal removal',
        J_after - np.diag(np.diag(J_after)),
        np.zeros((3, 3)),
        1e-12,
        1e-12,
        'residual() must remove off-diagonal tensor components after weak ordering',
    )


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
