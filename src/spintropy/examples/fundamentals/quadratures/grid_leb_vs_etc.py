"""
Heuristic vs Lebedev spherical quadrature bake-off, illus-
trating the fact that, well... heuristic grids suck.

Translated from grid_leb_vs_etc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import os

from spintropy import (
    grid_fibon,
    grid_igloo,
    grid_test,
    grid_trian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    matload,
    repulsion,
    scale_figure,
    spinach_capture,
    voronoisphere,
)

import matplotlib.pyplot as plt


def grid_leb_vs_etc():
    """Heuristic vs Lebedev spherical quadrature comparison."""

    # Grid data directory
    grid_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'kernel', 'grids')

    # Evaluate Lebedev grid
    leb_data = matload(os.path.join(grid_dir, 'leb_2ang_rank_29.mat'))
    alphas_leb = leb_data['alphas'].ravel()
    betas_leb = leb_data['betas'].ravel()
    gammas_leb = leb_data['gammas'].ravel()
    weights_leb = leb_data['weights'].ravel()
    ranks = np.arange(4, 61, 2)
    perf_leb = grid_test(alphas_leb, betas_leb, gammas_leb, weights_leb, ranks, 'Y_lm')

    # Evaluate Repulsion grid with Voronoi weights
    alphas_rep, betas_rep, gammas_rep, _ = repulsion(len(alphas_leb), 3, 10000)
    xyz = np.array([np.sin(betas_rep) * np.cos(gammas_rep), np.sin(betas_rep) * np.sin(gammas_rep), np.cos(betas_rep)])
    _, _, _, weights_rep = voronoisphere(xyz)
    weights_rep = np.abs(np.asarray(weights_rep).ravel()) / (4 * np.pi)
    perf_rep = grid_test(alphas_rep, betas_rep, gammas_rep, weights_rep, ranks, 'Y_lm')

    # Evaluate ZCWn grid with Voronoi weights
    alphas_zcw, betas_zcw, gammas_zcw, weights_zcw, _ = grid_fibon('zcwn', 302)
    perf_zcw = grid_test(alphas_zcw, betas_zcw, gammas_zcw, weights_zcw, ranks, 'Y_lm')

    # Evaluate Igloo grid with Voronoi weights
    alphas_igl, betas_igl, gammas_igl, weights_igl, _ = grid_igloo(17)
    perf_igl = grid_test(alphas_igl, betas_igl, gammas_igl, weights_igl, ranks, 'Y_lm')

    # Evaluate Stoll grid with Voronoi weights
    alphas_esp, betas_esp, gammas_esp, weights_esp, _ = grid_trian('stoll', 9)
    perf_esp = grid_test(alphas_esp, betas_esp, gammas_esp, weights_esp, ranks, 'Y_lm')

    # Evaluate ASG grid with Voronoi weights
    alphas_asg, betas_asg, gammas_asg, weights_asg, _ = grid_trian('asg', 9)
    perf_asg = grid_test(alphas_asg, betas_asg, gammas_asg, weights_asg, ranks, 'Y_lm')

    # Evaluate SOPHE grid with Voronoi weights
    alphas_sop, betas_sop, gammas_sop, weights_sop, _ = grid_trian('sophe', 9)
    perf_sop = grid_test(alphas_sop, betas_sop, gammas_sop, weights_sop, ranks, 'Y_lm')

    # Plot the profiles
    kfigure()
    ax = plt.gca()
    ax.plot(ranks, perf_rep)
    ax.plot(ranks, perf_esp)
    ax.plot(ranks, perf_leb, 'k-')
    ax.plot(ranks, perf_sop)
    ax.plot(ranks, perf_zcw)
    ax.plot(ranks, perf_igl)
    ax.plot(ranks, perf_asg)
    kgrid(ax=ax)
    ax.set_ylim([1e-16, 1])
    ax.set_yscale('log')
    ax.set_xlim([0, 64])

    # Residual cosmetics
    kxlabel('spherical rank', ax=ax)
    kylabel('integration error', ax=ax)
    klegend(
        [
            'Repulsion, 302 pts',
            'EasySpin, 326 pts',
            'Lebedev, 302 pts',
            'SOPHE, 326 pts',
            'ZCWn, 302 pts',
            'Igloo, 328 pts',
            'ASG, 326 pts',
        ],
        loc='best',
        ax=ax,
    )
    scale_figure(np.array([1.0, 0.75]))

    # Record the outputs for parity comparison
    spinach_capture(
        perf_esp=perf_esp,
        perf_leb=perf_leb,
        perf_sop=perf_sop,
        perf_zcw=perf_zcw,
        perf_igl=perf_igl,
        perf_asg=perf_asg,
    )


if __name__ == '__main__':
    grid_leb_vs_etc()
