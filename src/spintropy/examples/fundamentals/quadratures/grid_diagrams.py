"""
Spherical grid diagrams for IK's book.

Translated from grid_diagrams.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import os

from spintropy import (
    add_citation,
    grid_fibon,
    grid_igloo,
    grid_plot,
    grid_trian,
    kfigure,
    matload,
    repulsion,
    scale_figure,
    spinach_capture,
)

import matplotlib.pyplot as plt


@add_citation('Kuprov2023', 'Spin dynamics textbook')
def grid_diagrams():
    """Spherical grid diagrams for various quadrature schemes."""

    # Plotting logistics - a compact two-by-three layout of 3D panels for grid_plot
    fig = kfigure(layout='constrained')
    scale_figure(np.array([1.5, 1.3]))
    axes = np.empty((2, 3), dtype=object)
    for row in range(2):
        for column in range(3):
            axes[row, column] = fig.add_subplot(2, 3, row * 3 + column + 1, projection='3d')

    # Grid data directory
    grid_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'kernel', 'grids')

    # Number sequence grid example - Fibonacci
    grid_fibon('fib', 321, plot=True, ax=axes[0, 0])
    axes[0, 0].text(-1.0, 0.95, 0.0, 'SEQ', va='center')
    axes[0, 0].text(1.0, -0.95, 0.0, '643', ha='right', va='center', color=[0.75, 0.75, 0.75])

    # Polyhedron subdivision grid - icosahedral
    icos_data = matload(os.path.join(grid_dir, 'icos_2ang_642pts.mat'))
    betas = icos_data['betas'].ravel()
    gammas = icos_data['gammas'].ravel()
    grid_plot(np.sin(betas) * np.cos(gammas), np.sin(betas) * np.sin(gammas), np.cos(betas), ax=axes[0, 1])
    axes[0, 1].text(-1.0, 0.95, 0.0, 'ICO', va='center')
    axes[0, 1].text(1.0, -0.95, 0.0, '642', ha='right', va='center', color=[0.75, 0.75, 0.75])

    # Polyhedron subdivision grid - octahedral
    grid_trian('stoll', 13, plot=True, ax=axes[0, 2])
    axes[0, 2].text(-1.0, 0.95, 0.0, 'OCT', va='center')
    axes[0, 2].text(1.0, -0.95, 0.0, '678', ha='right', va='center', color=[0.75, 0.75, 0.75])

    # Optimisation grid - repulsion
    _, betas, gammas, _ = repulsion(620, 3, 200)
    grid_plot(np.sin(betas) * np.cos(gammas), np.sin(betas) * np.sin(gammas), np.cos(betas), ax=axes[1, 0])
    axes[1, 0].text(-1.0, 0.95, 0.0, 'OPT', va='center')
    axes[1, 0].text(1.0, -0.95, 0.0, '620', ha='right', va='center', color=[0.75, 0.75, 0.75])

    # Natural world inspiration grid - Igloo
    grid_igloo(23, plot=True, ax=axes[1, 1])
    axes[1, 1].text(-1.0, 0.95, 0.0, 'NAT', va='center')
    axes[1, 1].text(1.0, -0.95, 0.0, '616', ha='right', va='center', color=[0.75, 0.75, 0.75])

    # "You are all wankers" - Vyacheslav Lebedev
    leb_data = matload(os.path.join(grid_dir, 'leb_2ang_rank_41.mat'))
    betas = leb_data['betas'].ravel()
    gammas = leb_data['gammas'].ravel()
    grid_plot(np.sin(betas) * np.cos(gammas), np.sin(betas) * np.sin(gammas), np.cos(betas), ax=axes[1, 2])
    axes[1, 2].text(-1.0, 0.95, 0.0, 'LEB', va='center')
    axes[1, 2].text(1.0, -0.95, 0.0, '590', ha='right', va='center', color=[0.75, 0.75, 0.75])

    plt.show()

    spinach_capture(betas=betas, gammas=gammas)


if __name__ == '__main__':
    grid_diagrams()
