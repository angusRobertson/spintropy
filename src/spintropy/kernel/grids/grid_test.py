"""
Plots grid integration quality as a function of spherical rank. The
quality is defined as the norm of the residual of spherical harmon-
ics or Wigner functions integrated using the grid provided. Syntax:

    grid_profile = grid_test(alphas, betas, gammas, weights, ranks, sfun, plot=False)

Parameters:

     alphas - alpha Euler angles of the grid, in radians,
              zeros for single-angle grids

      betas - beta Euler angles of the grid, in radians

     gammas - gamma Euler angles of the grid, in radians,
              zeros for two-angle grids

    weights - point weights of the grid

      ranks - spherical ranks to consider (1D array)

       sfun - spherical function type: for three-angle
              grids use 'D_lmn', for two-angle grids use
              'Y_lm', for single-angle grids use 'Y_l0'.

       plot - keyword, plots the grid profile when True,
              False by default

Outputs:

    grid_profile - a vector of residual norms in each spherical rank

Translated from grid_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_test.m

"""

from __future__ import annotations

import operator

import numpy as np
import matplotlib.pyplot as plt

from spintropy import wigner, krondelta, parfor, num2str, kxlabel, kylabel


def _grid_test_algorithm(n, rank, alphas, betas, gammas, weights):
    """One grid point."""

    # Weighted Wigner matrix at this grid point
    return weights[n] * wigner(rank, alphas[n], betas[n], gammas[n])


def grid_test(
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    weights: np.ndarray,
    ranks: np.ndarray,
    sfun: str,
    plot: bool = False,
) -> np.ndarray:
    """Tests grid integration quality across spherical ranks.

    Parameters
    ----------
    alphas : numpy.ndarray
        (n,) array of alpha Euler angles (radians).

    betas : numpy.ndarray
        (n,) array of beta Euler angles (radians).

    gammas : numpy.ndarray
        (n,) array of gamma Euler angles (radians).

    weights : numpy.ndarray
        (n,) array of point weights.

    ranks : numpy.ndarray
        1D array of non-negative integer spherical ranks to test.

    sfun : str
        Spherical function type: 'D_lmn', 'Y_lm', or 'Y_l0'.

    plot : bool, optional
        If True, plot the grid profile. Default False.

    Returns
    -------
    grid_profile : numpy.ndarray
        1D array of residual norms, one per rank.
    """

    # Check consistency
    _grumble(alphas, betas, gammas, weights, ranks, sfun)

    # Preallocate the answer
    grid_profile = np.zeros(len(ranks))

    # Loop over spherical ranks
    for k_idx, rank in enumerate(ranks):
        # Preallocate Wigner matrix
        dim = 2 * rank + 1
        D = np.zeros((dim, dim), dtype=complex)

        # Loop over grid points
        D = parfor(
            _grid_test_algorithm,
            range(len(alphas)),
            (rank, alphas, betas, gammas, weights),
            reduction=operator.add,
            initial=D,
        )

        # Update grid profile
        if sfun == 'D_lmn':
            grid_profile[k_idx] = np.linalg.norm(D, 2) - krondelta(0, rank)
        elif sfun == 'Y_lm':
            grid_profile[k_idx] = np.linalg.norm(D[rank, :], 2) - krondelta(0, rank)
        elif sfun == 'Y_l0':
            grid_profile[k_idx] = np.abs(D[rank, rank]) - krondelta(0, rank)
        else:
            raise ValueError('unknown diagnostics function.')

        # Update the user
        print(f'Spherical rank {rank}, residual {sfun} norm: {num2str(grid_profile[k_idx])}')

    # Do the plotting
    if plot:
        fig, ax = plt.subplots()
        ax.plot(ranks, grid_profile)
        kxlabel('spherical rank', ax=ax)
        kylabel('integration residual', ax=ax)
        ax.grid(True)

    return grid_profile


def _grumble(
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    weights: np.ndarray,
    ranks: np.ndarray,
    sfun: str,
) -> None:
    """Consistency enforcement for grid_test."""
    alphas = np.asarray(alphas)
    betas = np.asarray(betas)
    gammas = np.asarray(gammas)
    weights = np.asarray(weights)
    ranks = np.asarray(ranks)

    if not np.isreal(alphas).all() or not np.all(np.isfinite(alphas)) or alphas.ndim != 1:
        raise ValueError('alphas must be a 1D array of real numbers.')
    if not np.isreal(betas).all() or not np.all(np.isfinite(betas)) or betas.ndim != 1:
        raise ValueError('betas must be a 1D array of real numbers.')
    if not np.isreal(gammas).all() or not np.all(np.isfinite(gammas)) or gammas.ndim != 1:
        raise ValueError('gammas must be a 1D array of real numbers.')
    if not np.isreal(weights).all() or not np.all(np.isfinite(weights)) or weights.ndim != 1 or np.any(weights <= 0):
        raise ValueError('weights must be a 1D array of positive real numbers.')
    if alphas.size != betas.size:
        raise ValueError('the number of elements in alphas and betas must be the same.')
    if betas.size != gammas.size:
        raise ValueError('the number of elements in betas and gammas must be the same.')
    if gammas.size != weights.size:
        raise ValueError('the number of elements in gammas and weights must be the same.')
    if (
        not np.isreal(ranks).all()
        or not np.all(np.isfinite(ranks))
        or ranks.ndim != 1
        or np.any(ranks < 0)
        or np.any(ranks != np.floor(ranks))
    ):
        raise ValueError('ranks must be a 1D array of non-negative integers.')
    if sfun not in ('D_lmn', 'Y_lm', 'Y_l0'):
        raise ValueError("sfun argument can be 'D_lmn', 'Y_lm' or 'Y_l0'.")
