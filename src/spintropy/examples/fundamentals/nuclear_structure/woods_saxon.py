"""
A loose implementation of single-nucleon Hamiltonian eigenfunction
calculation in the three-dimensional Woods-Saxon potential. Units,
when not SI, are femtometres and MeV.

Translated from woods_saxon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags as spdiags
from scipy.sparse.linalg import eigsh

from spintropy import fdlap, kfigure, ktitle, kxlabel, kylabel, kzlabel, num2str, spinach_capture, volplot

import matplotlib.pyplot as plt


def woods_saxon(mass_number=20, level_number=5):
    """Woods-Saxon potential eigenfunction calculation."""

    # Fundamental constants
    r0 = 1.25
    V0 = 50
    a = 0.5
    # SI units
    hbar = 1.054571817e-34
    pmass = 1.6726219e-27
    eV = 1.602176634e-19

    # Nuclear radius
    r_nuc = r0 * mass_number ** (1 / 3)

    # Simulation box dimensions
    box_extents = 3 * np.array([-r_nuc, r_nuc, -r_nuc, r_nuc, -r_nuc, r_nuc])
    box_sizes = 6 * np.array([r_nuc, r_nuc, r_nuc])
    box_npts = np.array([50, 50, 50])

    # Laplacian part
    premult = 1e-6 * 1e30 * hbar**2 / (2 * pmass * eV)
    L = premult * fdlap(box_npts, box_sizes, 5)

    # Potential part on the periodic grid of fdlap
    X = box_extents[0] + np.arange(box_npts[0]) * box_sizes[0] / box_npts[0]
    Y = box_extents[2] + np.arange(box_npts[1]) * box_sizes[1] / box_npts[1]
    Z = box_extents[4] + np.arange(box_npts[2]) * box_sizes[2] / box_npts[2]
    X, Y, Z = np.meshgrid(X, Y, Z, indexing='ij')
    R = np.sqrt(X**2 + Y**2 + Z**2)
    V = -V0 / (1 + np.exp((R - r_nuc) / a))

    # Plot extents ending at the last grid point
    # KEEP: 5d3bb349608253aa16efe0
    plot_extents = box_extents.copy()
    plot_extents[[1, 3, 5]] = box_extents[[1, 3, 5]] - box_sizes / box_npts

    # Plot the potential
    kfigure()
    volplot(V, plot_extents)
    ktitle('Woods-Saxon potential, M=' + num2str(mass_number))
    kxlabel('X, fm')
    kylabel('Y, fm')
    kzlabel('Z, fm')

    # Assemble the Hamiltonian
    n_total = int(np.prod(box_npts))
    H = spdiags(V.ravel(order='F'), offsets=0, shape=(n_total, n_total)) - L

    # Get the state
    E, psi = eigsh(H, k=level_number, which='SA')
    print('Energies, MeV:')
    print(E)

    # Plot the state
    psi_plot = np.real(psi[:, level_number - 1]).reshape(box_npts, order='F')
    kfigure()
    volplot(psi_plot, plot_extents)
    ktitle('Eig ' + num2str(level_number) + ' ,real part')
    kxlabel('X, fm')
    kylabel('Y, fm')
    kzlabel('Z, fm')

    plt.show()

    spinach_capture(V=V, E=E)


if __name__ == '__main__':
    woods_saxon()
