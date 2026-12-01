"""
Computes the molar magnetization vector at the thermal equilibrium at
the temperature specified in inter['temperature'] and magnetic field spe-
cified in sys['magnet'] (assumed to be along the Z-axis), averaged over
system orientations using the spherical grid specified. Syntax:

    magn = eqmag(spin_system, parameters)

Parameters:

    parameters['grid'] - spherical grid for averaging

Outputs:

    magn - molar magnetization vector [Mx My Mz] in [Na*mu_bohr]

Note: the use of bas['formalism'] = 'zeeman-hilb' is required.

Note: Spinach uses NMR convention for the exchange coupling: exchange
      interaction term in the Hamiltonian is 2*pi*J*(LxSx+LySy+LzSz)
      where J is in Hz.

Translated from eqmag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=eqmag.m

"""

from __future__ import annotations

import os
import numpy as np
import scipy.sparse as sps

from spintropy import matload
from spintropy import gtensorof, operator, hamiltonian, assume, equilibrium, euler2dcm, parfor


def _eqmag_algorithm(k, alphas, betas, gammas, problem_dim, nspins, g, Sx, Sy, Sz, spin_system, I_ham, Q_ham, weights):
    """One grid orientation."""

    # Get the rotation matrix
    R = euler2dcm(np.array([alphas[k], betas[k], gammas[k]]))

    # Start magnetic moment operators
    mx = sps.csc_matrix((problem_dim, problem_dim))
    my = sps.csc_matrix((problem_dim, problem_dim))
    mz = sps.csc_matrix((problem_dim, problem_dim))

    # Compute the detection operator
    for n in range(nspins):
        # Rotate g-tensor (because we rotate the molecule, not the field)
        g_rot = R @ g[n] @ R.T

        # Build magnetic moment operators
        mx = mx - g_rot[0, 0] * Sx[n] - g_rot[0, 1] * Sy[n] - g_rot[0, 2] * Sz[n]
        my = my - g_rot[1, 0] * Sx[n] - g_rot[1, 1] * Sy[n] - g_rot[1, 2] * Sz[n]
        mz = mz - g_rot[2, 0] * Sx[n] - g_rot[2, 1] * Sy[n] - g_rot[2, 2] * Sz[n]

    # Get the equilibrium density matrix
    rho = equilibrium(spin_system, I_ham, Q_ham, np.array([alphas[k], betas[k], gammas[k]]))

    # Normalize density
    if sps.issparse(rho):
        rho_trace = rho.diagonal().sum()
    else:
        rho_trace = np.trace(rho)
    rho = rho / rho_trace

    # Get the magnetisation vector in Bohr magnetons per mol
    return weights[k] * np.array([_trace_product(rho, mx), _trace_product(rho, my), _trace_product(rho, mz)])


def _trace_product(rho_mat: np.ndarray | sps.spmatrix, op: np.ndarray | sps.spmatrix) -> complex:
    """Compute trace(rho @ op) efficiently."""
    if sps.issparse(rho_mat) and sps.issparse(op):
        return (rho_mat.multiply(op.T)).sum()
    elif sps.issparse(rho_mat):
        return (rho_mat.toarray() * op.T).sum()
    elif sps.issparse(op):
        return (rho_mat * op.T.toarray()).sum()
    else:
        return np.trace(rho_mat @ op)


def eqmag(spin_system: dict, parameters: dict) -> np.ndarray:
    """Compute equilibrium molar magnetization vector.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Must contain 'grid' key specifying the spherical
        averaging grid name.

    Returns
    -------
    magn : ndarray
        Molar magnetization vector [Mx, My, Mz] in Na*mu_bohr units.
    """
    # Check consistency
    _grumble(spin_system, parameters)

    # Get the number of spins
    nspins = spin_system['comp']['nspins']

    # Get the g-tensor for each spin in Bohr magneton units
    g = [None] * nspins
    for n in range(nspins):
        g[n] = gtensorof(spin_system, n)

    # Get Sx, Sy, Sz operators for each spin
    Sx = [None] * nspins
    Sy = [None] * nspins
    Sz = [None] * nspins
    for n in range(nspins):
        Lp = operator(spin_system, ['L+'], [n])
        Lm = operator(spin_system, ['L-'], [n])
        Sx[n] = (Lp + Lm) / 2
        Sy[n] = (Lp - Lm) / 2j
        Sz[n] = operator(spin_system, ['Lz'], [n])

    # Define the problem dimension
    problem_dim = int(np.prod(spin_system['comp']['mults']))

    # Get Hamiltonian components
    spin_system_lf = assume(spin_system, 'labframe')
    I_ham, Q_ham = hamiltonian(spin_system_lf, compute_aniso=True)

    # Load the spherical grid
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'] + '.mat')
    sph_grid = matload(grid_path)
    weights = sph_grid['weights'].ravel()
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()

    # Get the magnetization vector started
    magn = np.array([0.0, 0.0, 0.0])

    # Loop over the grid
    magn = parfor(
        _eqmag_algorithm,
        range(len(weights)),
        (alphas, betas, gammas, problem_dim, nspins, g, Sx, Sy, Sz, spin_system, I_ham, Q_ham, weights),
        reduction=lambda a, b: a + b,
        initial=magn,
    )

    # Keep the real part
    magn = np.real(magn)

    return magn


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Input validation for eqmag."""
    # Validate the formalism
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('zeeman-hilb formalism is required.')

    # Validate grid
    if 'grid' not in parameters:
        raise ValueError("spherical averaging grid must be specified in parameters['grid'] variable.")
    if not parameters['grid']:
        raise ValueError("parameters['grid'] variable cannot be empty.")
    if not isinstance(parameters['grid'], str):
        raise ValueError("parameters['grid'] variable must be a character string.")
