"""
Import, Voronoi tessellation, and plotting of the hydrodynamic
mesh and velocity field from COMSOL.

Translated from show_mesh.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    sylwia.ostrowska@kit.edu
    marcel.utz@kit.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import bootstrap, comsol_import, kfigure, klegend, mesh_plot, spinach_capture


def show_mesh():
    """Import, tessellate, and plot the COMSOL mesh and velocity field."""

    # Import hydrodynamics information
    comsol = {}
    comsol['mesh_file'] = demodata_path('txt', 'chip_mesh.txt')
    comsol['velo_file'] = demodata_path('txt', 'chip_velo.txt')
    comsol['crop'] = [[286.8, 287.5], [576.0, 579.0]]
    # fmt: off
    comsol['inactivate'] = np.array([
        9, 10, 19, 30, 20, 25, 14, 13,
        3372, 3373, 3380, 3381, 3382,
        3386, 3169, 3185, 3201, 3054,
        3077, 3055, 3053, 3078, 3186,
        3168, 875, 899, 897, 877, 876,
        860, 858, 885, 859, 883]) - 1
    # fmt: on
    mesh = comsol_import(comsol)

    # No spin system here
    spin_system = bootstrap()
    spin_system['mesh'] = mesh

    # Draw the mesh
    kfigure()
    mesh_plot(spin_system, 2, 0)
    plt.xlim([286.88, 287.42])
    plt.ylim([578.07, 578.50])
    klegend(['triangles', 'rectangles', 'tessellation', 'velocities'], loc='best')
    plt.show()

    spinach_capture(
        mesh_x=mesh['x'], mesh_y=mesh['y'], mesh_u=mesh['u'], mesh_v=mesh['v'], mesh_vor_weights=mesh['vor']['weights']
    )


if __name__ == '__main__':
    show_mesh()
