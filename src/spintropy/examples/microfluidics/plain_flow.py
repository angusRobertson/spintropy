"""
Simple flow simulation with no dynamics in the spin subspace:
longitudinal magnetisation is tracked as a function of time
after injection into the flow field imported from COMSOL with
a diffusion term also present. The tail of the pipe has drain-
age terms set up using a kinetics superoperator phantom.

Translated from plain_flow.m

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

from spintropy import assume, basis, create, frqoffset, hamiltonian, relaxation, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import state, meshflow, fpl2phan, comsol_import, mesh_plot, conc_plot, simple_flow, kfigure
from spintropy import kzlabel, scale_figure


def plain_flow():
    """Simple flow simulation without spin dynamics."""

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

    # One proton
    sys = {'magnet': 14.1, 'isotopes': ['1H']}

    # Chemical shift (water)
    inter = {'zeeman': {'scalar': [0.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic switches
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system['mesh'] = mesh

    # Number of Voronoi cells
    ncells = spin_system['mesh']['vor']['ncells']

    # Initial condition: Lz in a few cells
    rho0_ph = np.zeros(ncells)
    rho0_ph[139:160] = 2
    parameters = {}
    parameters['rho0_ph'] = [rho0_ph]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]

    # Detection state: Lz in all cells
    parameters['coil_ph'] = [np.ones(ncells)]
    parameters['coil_st'] = [state(spin_system, 'Lz', '1H')]

    # Sequence and timing parameters, step length in seconds
    parameters['spins'] = ['1H']
    parameters['offset'] = 0
    parameters['dt'] = 50
    parameters['npoints'] = 200

    # Set assumptions
    spin_system = assume(spin_system, 'nmr')

    # Same Hamiltonian everywhere
    H, _ = hamiltonian(spin_system)
    H = frqoffset(spin_system, H, parameters)
    parameters['H_op'] = [H]
    parameters['H_ph'] = [np.ones(ncells)]

    # Same relaxation everywhere
    parameters['R_op'] = [relaxation(spin_system)]
    parameters['R_ph'] = [np.ones(ncells)]

    # Diffusion coefficient, m^2/s
    parameters['diff'] = 1e-7

    # Drainage in the distal pipe
    drainage = np.zeros(ncells)
    drainage[2599:] = -0.01
    parameters['K_op'] = [sps.eye(4)]
    parameters['K_ph'] = [drainage]

    # Get the trajectory of simple flow
    traj = meshflow(spin_system, simple_flow, parameters)

    # Extract the observable quantity
    coil = state(spin_system, 'Lz', '1H')
    traj_arr = np.asarray(traj.todense()) if hasattr(traj, 'todense') else np.asarray(traj)
    traj_arr = traj_arr.ravel(order='F')
    traj = fpl2phan(traj_arr, coil, [ncells, parameters['npoints']])

    # Make a figure
    fig = kfigure()
    scale_figure(np.array([1.5, 1.5]))
    ax = fig.add_subplot(111, projection='3d')

    # A perspective camera five box diagonals from the centre of the box, at elevation 15 and azimuth -110
    # DIV: 8a7db5d580643fd9f2883c
    ax.set_proj_type('persp', focal_length=5 * np.linalg.norm(ax.get_box_aspect()) / 10)
    ax.view_init(elev=15, azim=-110)

    # Set Z axis extents
    spin_system['mesh']['zext'] = [-0.02, 0.02]

    # Run through trajectory
    for n in range(traj.shape[1]):
        # Clear the axes before drawing the frame
        ax.cla()

        # Get the concentrations
        conc = np.real(traj[:, n]).ravel()

        # Update the figure
        mesh_plot(spin_system, 0, 0, ax=ax)
        conc_plot(spin_system, conc, ax=ax)
        ax.set_zlim(spin_system['mesh']['zext'])
        kzlabel('concentration, a.u.', ax=ax)

        # Data units along x, y and z in the ratio 1 : 1 : 0.05
        # DIV: 33f96f8e5d74ff6620c840
        spans = np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()), np.ptp(ax.get_zlim())])
        ax.set_box_aspect(spans / np.array([1, 1, 0.05]))

        # Orbit the camera by half a degree of azimuth
        ax.view_init(elev=ax.elev, azim=ax.azim + 0.5)
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(conc=conc)


if __name__ == '__main__':
    plain_flow()
