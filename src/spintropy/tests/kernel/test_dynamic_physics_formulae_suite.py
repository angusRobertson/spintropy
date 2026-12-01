"""
Tests deterministic physical formula utility helpers. Syntax:

    test_dynamic_physics_formulae_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks spin addition, point-dipole tensors, hyperfine tensors,
exponential drops, skew-normal densities, oscillator grids, hydrodynamic
derivative construction, and spherical-tensor projection metadata.

Translated from test_dynamic_physics_formulae_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    add_spins,
    expdrop,
    fdmat,
    hydrodynamics,
    oscillator,
    snormpdf,
    sphten2zeeman,
    spin,
    xyz2dd,
    xyz2hfc,
)
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_physics_formulae_suite():
    """closed-form physical helper formulae must match their analytic definitions on small systems."""

    # Check Clebsch-Gordan reduction of two spin-half irreps
    mults, proj = add_spins(1 / 2, 1 / 2)
    P = np.hstack([proj[0], proj[1]])
    test_true(
        'add_spins multiplicities',
        np.array_equal(mults, [1, 3]),
        'two spin-half irreps reduce into one singlet and one triplet irrep',
    )
    test_close(
        'add_spins projector unity',
        P.conj().T @ P,
        np.eye(4),
        1e-12,
        1e-12,
        'canonical projectors returned by add_spins must be orthonormal',
    )
    test_close(
        'add_spins complete basis',
        P @ P.conj().T,
        np.eye(4),
        1e-12,
        1e-12,
        'singlet and triplet projectors must span the four-dimensional product space',
    )

    # Check point-dipole coupling for a one-Angstrom z-axis displacement
    hbar = 1.054571628e-34
    mu0 = 4 * np.pi * 1e-7
    # DIV: 176e024de4477cd66d6c91
    d, alp, bet, gam, M = xyz2dd(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), '1H', '13C', compute_matrix=True)
    # DIV: a875660bfd09685a9b1fb3
    d_ref = spin('1H')[1] * spin('13C')[1] * hbar * mu0 / (4 * np.pi * (1e-10) ** 3)
    test_close(
        'xyz2dd coupling constant',
        d,
        d_ref,
        1e-6,
        1e-12,
        'the point-dipole constant is gamma1*gamma2*hbar*mu0/(4*pi*r^3)',
    )
    test_close(
        'xyz2dd euler angles',
        np.array([alp, bet, gam]),
        np.array([0.0, 0.0, 0.0]),
        1e-14,
        1e-14,
        'a z-axis dipolar tensor is already in its principal-axis frame',
    )
    test_close(
        'xyz2dd tensor',
        M,
        d_ref * np.diag([1.0, 1.0, -2.0]),
        1e-6,
        1e-12,
        'a z-axis point dipole has traceless principal values d, d, and -2d',
    )

    # Check point electron-nucleus hyperfine tensor for a z-axis displacement
    A = xyz2hfc(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), '1H')
    C = 1e4 * spin('1H')[1] * hbar * mu0 / (4 * np.pi * (1e-10) ** 3)
    test_close(
        'xyz2hfc point tensor',
        A,
        C * np.diag([-1.0, -1.0, 2.0]),
        1e-4,
        1e-12,
        'a z-axis point electron gives a Gauss hyperfine tensor proportional to diag(-1,-1,2)',
    )

    # Check exponential drop values at exact quartering points
    rate = np.log(4)
    drop = expdrop(5, 1, 2, 3, rate)
    test_close(
        'expdrop exact points',
        drop,
        np.array([5.0, 9 / 5, 1.0]),
        1e-14,
        1e-14,
        'with rate log(4) over two seconds the middle exponential factor is one quarter',
    )

    # Check skew-normal density reduces to the normal density at zero skew
    x = np.array([-1.0, 0.0, 1.0])
    p = snormpdf(x, 0, 1, 0)
    p_ref = np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
    test_close(
        'snormpdf zero skew',
        p,
        p_ref,
        1e-15,
        1e-15,
        'Azzalini skew-normal density is the ordinary normal density when alpha is zero',
    )

    # Check oscillator coordinate grid and coordinate operator
    parameters: dict = {}
    parameters['frc_cnst'] = 4
    parameters['par_mass'] = 2
    parameters['grv_cnst'] = 0
    parameters['n_points'] = 11
    parameters['box_size'] = 10
    H_oscl, X_oscl, xgrid = oscillator(parameters)
    test_close(
        'oscillator grid',
        xgrid,
        np.arange(-5, 6, dtype=float).reshape(-1, 1),
        1e-15,
        1e-15,
        'oscillator grid points must span the box uniformly and symmetrically',
    )
    # DIV: eed28dfc9f7c78b7d51f4a
    test_close(
        'oscillator coordinate operator',
        np.asarray(X_oscl.diagonal()).reshape(-1, 1),
        xgrid,
        1e-15,
        1e-15,
        'the oscillator coordinate operator must have the grid on its diagonal',
    )
    test_close(
        'oscillator hermiticity',
        H_oscl - H_oscl.conj().T,
        np.zeros((11, 11)),
        1e-15,
        1e-15,
        'the finite-difference oscillator Hamiltonian must be Hermitian',
    )

    # Check one-dimensional hydrodynamic derivative construction
    hydro_spin_system: dict = {'sys': {}}
    hydro_spin_system['sys']['enable'] = ['polyadic']
    hydro_params: dict = {}
    hydro_params['dims'] = 10
    hydro_params['npts'] = 10
    hydro_params['deriv'] = ['period', 3]
    Fx, Fy, Fz = hydrodynamics(hydro_spin_system, hydro_params)
    Dx = fdmat(10, 3, 1) / (hydro_params['dims'] / hydro_params['npts'])
    test_close(
        'hydrodynamics one-dimensional Fx',
        inflate(Fx),
        -1j * Dx,
        1e-15,
        1e-15,
        'one-dimensional hydrodynamics must wrap the finite-difference derivative in a polyadic',
    )
    test_true(
        'hydrodynamics empty transverse axes',
        _is_empty(Fy) and _is_empty(Fz),
        'unused y and z hydrodynamic derivative operators must be empty in one dimension',
    )

    # Check spherical-tensor to Zeeman projection metadata on one spin-half
    # DIV: 0b763f5b3493f5de530582
    spin_system: dict = {'comp': {}, 'bas': {}}
    spin_system['comp']['mults'] = [2]
    spin_system['bas']['formalism'] = 'sphten-liouv'
    spin_system['bas']['basis'] = np.arange(4).reshape(-1, 1)
    P = sphten2zeeman(spin_system)
    test_true(
        'sphten2zeeman dimensions',
        P.shape == (4, 4) and np.linalg.matrix_rank(P.toarray()) == 4,
        'one spin-half has four spherical-tensor basis states and four Zeeman-Liouville states',
    )


def _is_empty(value: object) -> bool:
    """Return True for a value that is None or has no elements.

    DIV: 90553c6e92aff548bb193a
    """

    # hydrodynamics leaves unused axes None
    if value is None:
        return True

    # A sparse matrix carries its own extent rather than a numpy size
    if sps.issparse(value):
        return bool(int(np.prod(value.shape)) == 0)

    # Everything else is empty when numpy counts no elements
    return bool(np.asarray(value).size == 0)
