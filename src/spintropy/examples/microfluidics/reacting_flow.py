"""
Flow in the absence of spin dynamics, but presence of two
unidirectional second-order chemical reactions.

Simulation time: seconds.

Translated from reacting_flow.m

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
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    bootstrap,
    comsol_import,
    conc_plot,
    flow_gen,
    kfigure,
    ktitle,
    kzlabel,
    mesh_plot,
    report,
    scale_figure,
    spinach_capture,
    step,
)
from spintropy.kernel.backend import to_cpu


def reacting_flow():
    """Flow with two second-order chemical reactions, no spin dynamics."""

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

    # Rate constants, mol/(L*s): k1 towards exo, k2 towards endo
    k1 = 2.0
    k2 = 1.0

    # Cycloaddition reaction generator, including solvent
    def K(x):
        return np.array(
            [
                [-k1 * x[1] - k2 * x[1], 0, 0, 0, 0],
                [0, -k1 * x[0] - k2 * x[0], 0, 0, 0],
                [0, k1 * x[0], 0, 0, 0],
                [0, k2 * x[0], 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )

    # Strong diffusion
    parameters = {}
    parameters['diff'] = 1e-7

    # Timing parameters
    dt = 20
    npoints = 280

    # Get diffusion and flow generator
    ncells = spin_system['mesh']['vor']['ncells']
    GF = flow_gen(spin_system, parameters)

    # Trajectory preallocation and the initial state
    traj = np.zeros((5, ncells, npoints + 1))
    traj[0, 1239, 0] = 0.50
    traj[1, 1245, 0] = 0.25

    # Time evolution loop
    for n in range(npoints):
        # Keep the user informed
        report(spin_system, f'chemistry time step {n + 1}/{npoints}')

        # Build a kinetics generator in each cell
        GK_blocks = []
        for k_cell in range(ncells):
            GK_blocks.append(K(traj[:, k_cell, n]))

        # Assemble the evolution generator:
        # block-diagonal kinetics + Kronecker flow-times-identity
        GK = 1j * sps.block_diag(GK_blocks, format='csr')
        G = GK + 1j * sps.kron(GF, sps.eye(5), format='csr')

        # Take the time step
        x_curr = traj[:, :, n].ravel(order='F')
        x_next = step(spin_system, G, x_curr, dt)
        # DIV: 6a5ed675aaf76ff53a43a3
        traj[:, :, n + 1] = to_cpu(np.reshape(x_next, (5, ncells), order='F'))

    # Make a figure with four perspective subplots, each camera five box diagonals from the centre of its box
    fig = kfigure()
    scale_figure(np.array([2.5, 2.5]))
    axes = []
    for idx in range(1, 5):
        ax = fig.add_subplot(2, 2, idx, projection='3d')
        # DIV: 00446095fa6fc667d296de
        ax.set_proj_type('persp', focal_length=5 * np.linalg.norm(ax.get_box_aspect()) / 10)
        ax.view_init(elev=15, azim=-110)
        axes.append(ax)

    # Subplot titles
    titles = ['cyclopentadiene', 'acrylonitrile', 'exo-NBCN', 'endo-NBCN']

    # Z-axis extents for reactants and products
    zext_react = [-0.005, 0.01]
    zext_prod = [-0.005 / 8, 0.01 / 8]
    aspect_react = [1, 1, 0.025]
    aspect_prod = [1, 1, 0.025 / 8]

    # Run through trajectory
    for n in range(traj.shape[2]):
        for idx in range(4):
            ax = axes[idx]
            ax.cla()

            # Get the concentrations
            conc = np.real(traj[idx, :, n]).ravel()

            # Select axis extents based on species
            if idx < 2:
                spin_system['mesh']['zext'] = zext_react
                aspect = aspect_react
            else:
                spin_system['mesh']['zext'] = zext_prod
                aspect = aspect_prod

            # Update the subplot
            mesh_plot(spin_system, 0, 0, ax=ax)
            conc_plot(spin_system, conc, ax=ax)
            ax.set_zlim(spin_system['mesh']['zext'])
            kzlabel('concentration, a.u.', ax=ax)

            # Data units along x, y and z in the ratio the species takes
            # DIV: 1d00fe7082888169a730ba
            spans = np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()), np.ptp(ax.get_zlim())])
            ax.set_box_aspect(spans / np.array(aspect))

            # Orbit the camera and title the subplot
            ax.view_init(elev=ax.elev + 0.02, azim=ax.azim + 0.5)
            ktitle(titles[idx], ax=ax)

        # Draw the frame
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(conc=conc)


if __name__ == '__main__':
    reacting_flow()
