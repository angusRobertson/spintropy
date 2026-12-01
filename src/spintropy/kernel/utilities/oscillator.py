"""
Harmonic oscillator infrastructure in 1D. Syntax:

    H_oscl, X_oscl, xgrid = oscillator(parameters)

Parameters:

    parameters['frc_cnst']    - force constant, N/m

    parameters['par_mass']    - particle mass, kg

    parameters['grv_cnst']    - gravitational acceleration, m/s^2

    parameters['n_points']    - number of discretization points

    parameters['box_size']    - oscillator box size, m

Outputs:

    H_oscl   -   oscillator Hamiltonian, Joules with hbar=1

    X_oscl   -   oscillator X operator, m

    xgrid    -   X coordinate grid, m

Note: gravitation is directed along the X axis. Finite difference
      derivative operators are used.

Note: the reduced Planck constant is set to 1 J*s in the kinetic
      energy term, so the Hamiltonian is also the generator of
      time evolution in rad/s, as in expm(-1i*H_oscl*t).

Translated from oscillator.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=oscillator.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fdmat


def oscillator(
    parameters: dict,
) -> tuple[sps.spmatrix, sps.spmatrix, np.ndarray]:
    """Harmonic oscillator infrastructure in 1D.

    Parameters
    ----------
    parameters : dict
        Must contain 'frc_cnst', 'par_mass', 'grv_cnst',
        'n_points', and 'box_size'.

    Returns
    -------
    tuple of (sparse matrix, sparse matrix, ndarray)
        (H_oscl, X_oscl, xgrid) - Hamiltonian, position operator,
        and coordinate grid.
    """

    # Check consistency
    _grumble(parameters)

    # Second derivative operator
    n_pts = parameters['n_points']
    box = parameters['box_size']
    d2_dx2 = ((n_pts - 1) / box) ** 2 * fdmat(n_pts, 5, 2)

    # Coordinate grid
    xgrid = np.linspace(-box / 2, box / 2, n_pts).reshape(-1, 1)

    # Coordinate operator
    X_oscl = sps.diags(xgrid.flatten(), 0, shape=(n_pts, n_pts), format='csc')

    # Boundary conditions
    if sps.issparse(d2_dx2):
        d2_dx2 = d2_dx2.tolil()
        d2_dx2[:, 0] = 0
        d2_dx2[:, -1] = 0
        d2_dx2[0, :] = 0
        d2_dx2[-1, :] = 0
        d2_dx2 = d2_dx2.tocsc()
    else:
        d2_dx2[:, 0] = 0
        d2_dx2[:, -1] = 0
        d2_dx2[0, :] = 0
        d2_dx2[-1, :] = 0

    # Hamiltonian
    H_oscl = (
        -(1 / (2 * parameters['par_mass'])) * d2_dx2
        + (parameters['frc_cnst'] / 2) * X_oscl @ X_oscl
        + parameters['par_mass'] * parameters['grv_cnst'] * X_oscl
    )

    return H_oscl, X_oscl, xgrid


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for oscillator inputs."""

    if 'frc_cnst' not in parameters:
        raise ValueError("force constant must be specified in parameters['frc_cnst'] variable.")
    if not (np.isscalar(parameters['frc_cnst']) and np.isreal(parameters['frc_cnst']) and parameters['frc_cnst'] > 0):
        raise ValueError("parameters['frc_cnst'] must be a positive real number.")

    if 'par_mass' not in parameters:
        raise ValueError("particle mass must be specified in parameters['par_mass'] variable.")
    if not (np.isscalar(parameters['par_mass']) and np.isreal(parameters['par_mass']) and parameters['par_mass'] > 0):
        raise ValueError("parameters['par_mass'] must be a positive real number.")

    if 'grv_cnst' not in parameters:
        raise ValueError("gravitational constant must be specified in parameters['grv_cnst'] variable.")
    if not (np.isscalar(parameters['grv_cnst']) and np.isreal(parameters['grv_cnst'])):
        raise ValueError("parameters['grv_cnst'] must be a real number.")

    if 'n_points' not in parameters:
        raise ValueError("number of grid points must be specified in parameters['n_points'] variable.")
    if not (
        np.isscalar(parameters['n_points'])
        and np.isreal(parameters['n_points'])
        and parameters['n_points'] == int(parameters['n_points'])
        and parameters['n_points'] >= 1
    ):
        raise ValueError("parameters['n_points'] must be a positive real integer.")

    if 'box_size' not in parameters:
        raise ValueError("box size must be specified in parameters['box_size'] variable.")
    if not (np.isscalar(parameters['box_size']) and np.isreal(parameters['box_size']) and parameters['box_size'] > 0):
        raise ValueError("parameters['box_size'] must be a positive real number.")


# Just in terms of allocation of time resources, religion is
# not very efficient. There's a lot more I could be doing on
# a Sunday morning.
#
# Bill Gates
