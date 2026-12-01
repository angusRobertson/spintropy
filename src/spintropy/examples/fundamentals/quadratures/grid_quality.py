"""
Performance analysis for the spherical and SO(3) integration
grids supplied with Spinach kernel.

Translated from grid_quality.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import os

from spintropy import grid_test, kfigure, kgrid, klegend, kxlabel, kylabel, num2str, spinach_capture
from spintropy.matlab.matload import matload


def grid_quality():
    """Performance analysis for spherical and SO(3) integration grids."""

    # Grid data directory
    grid_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'kernel', 'grids')

    # ---- Two-angle REPULSION grids ----

    # Create a figure
    fig1 = kfigure()
    ax1 = fig1.add_subplot()
    ax1.set_yscale('log')
    legend_txt = []

    # Loop over two-angle REPULSION grids
    for n in [100, 200, 400, 800, 1600, 3200, 6400, 12800]:
        # Load the grid
        data = matload(os.path.join(grid_dir, f'rep_2ang_{num2str(n)}pts_sph.mat'))
        alphas = data['alphas'].ravel()
        betas = data['betas'].ravel()
        gammas = data['gammas'].ravel()
        weights = data['weights'].ravel()

        # Evaluate the grid
        ranks = np.arange(0, 81)
        grid_profile = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')

        # Plot the evaluation
        ax1.plot(ranks[1:], grid_profile[1:])
        ax1.set_xmargin(0.0)
        ax1.set_ymargin(0.0)
        legend_txt.append(f'REPULSION {num2str(n)} pts')

    # Residual cosmetics
    kxlabel('spherical rank', ax=ax1)
    kylabel('integration error', ax=ax1)
    klegend(legend_txt, ax=ax1, loc='best')
    kgrid(ax1)

    # ---- Three-angle REPULSION grids ----

    # Create a figure
    fig2 = kfigure()
    ax2 = fig2.add_subplot()
    ax2.set_yscale('log')
    legend_txt = []

    # Loop over three-angle REPULSION grids
    for n in [100, 200, 400, 800, 1600, 3200, 6400, 12800]:
        # Load the grid
        data = matload(os.path.join(grid_dir, f'rep_3ang_{num2str(n)}pts.mat'))
        alphas = data['alphas'].ravel()
        betas = data['betas'].ravel()
        gammas = data['gammas'].ravel()
        weights = data['weights'].ravel()

        # Evaluate the grid
        ranks = np.arange(0, 31)
        grid_profile = grid_test(alphas, betas, gammas, weights, ranks, 'D_lmn')

        # Plot the evaluation
        ax2.plot(ranks[1:], grid_profile[1:])
        ax2.set_xmargin(0.0)
        ax2.set_ymargin(0.0)
        legend_txt.append(f'REPULSION {num2str(n)} pts')

    # Residual cosmetics
    kxlabel('spherical rank', ax=ax2)
    kylabel('integration error', ax=ax2)
    klegend(legend_txt, ax=ax2, loc='best')
    kgrid(ax2)

    # ---- Two-angle Lebedev grids ----

    # Create a figure
    fig3 = kfigure()
    ax3 = fig3.add_subplot()
    ax3.set_yscale('log')
    legend_txt = []

    # Loop over two-angle Lebedev grids
    for n in [5, 17, 29, 41, 53]:
        # Load the grid
        data = matload(os.path.join(grid_dir, f'leb_2ang_rank_{num2str(n)}.mat'))
        alphas = data['alphas'].ravel()
        betas = data['betas'].ravel()
        gammas = data['gammas'].ravel()
        weights = data['weights'].ravel()

        # Set even ranks
        ranks = np.arange(2, 101, 2)

        # Evaluate the grid
        grid_profile = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')

        # Plot the evaluation
        ax3.plot(ranks[1:], grid_profile[1:])
        ax3.set_xmargin(0.0)
        ax3.set_ymargin(0.0)
        legend_txt.append(f'Lebedev rank {num2str(n)}')

    # Residual cosmetics
    kxlabel('spherical rank', ax=ax3)
    kylabel('integration error', ax=ax3)
    klegend(legend_txt, ax=ax3, loc='best')
    kgrid(ax3)

    spinach_capture(grid_profile=grid_profile, ranks=ranks)


if __name__ == '__main__':
    grid_quality()
