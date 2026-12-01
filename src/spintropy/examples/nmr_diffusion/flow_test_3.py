"""
Circular flow in three-dimensional space in the absence
of spin dynamics.

Translated from flow_test_3.m

Calculation time: minutes, faster on GPU.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, evolution, kfigure, kgrid, spinach_capture, v2fplanck, volplot
from spintropy.kernel.overloads.polyadic.inflate import inflate


def flow_test_3():
    """Circular flow in 3D space, no spin dynamics."""

    # Ghost spin
    sys = {'isotopes': ['G'], 'magnet': 5.9}

    # No spin interactions
    inter = {'zeeman': {'matrix': [None]}, 'coupling': {'matrix': [[None]]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options, add 'gpu' to run on a GPU
    sys['enable'] = ['greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry
    parameters = {}
    parameters['dims'] = [0.02, 0.02, 0.02]
    parameters['npts'] = [50, 50, 50]
    parameters['deriv'] = ['period', 7]

    # Get a 3D grid, in matrix indexing
    X, Y, Z = np.meshgrid(
        np.linspace(-parameters['dims'][0] / 2, parameters['dims'][0] / 2, parameters['npts'][0]),
        np.linspace(-parameters['dims'][1] / 2, parameters['dims'][1] / 2, parameters['npts'][1]),
        np.linspace(-parameters['dims'][2] / 2, parameters['dims'][2] / 2, parameters['npts'][2]),
        indexing='ij',
    )

    # Get circular wind vectors
    parameters['u'] = -1000 * Y
    parameters['v'] = +1000 * X
    parameters['w'] = np.zeros_like(X)

    # Constant diffusion tensor field
    parameters['dxx'] = 8e-6 * np.ones(parameters['npts'])
    parameters['dxy'] = np.zeros(parameters['npts'])
    parameters['dxz'] = np.zeros(parameters['npts'])
    parameters['dyx'] = np.zeros(parameters['npts'])
    parameters['dyy'] = 8e-6 * np.ones(parameters['npts'])
    parameters['dyz'] = np.zeros(parameters['npts'])
    parameters['dzx'] = np.zeros(parameters['npts'])
    parameters['dzy'] = np.zeros(parameters['npts'])
    parameters['dzz'] = 8e-6 * np.ones(parameters['npts'])

    # Get the initial condition (three Gaussians with alternating signs)
    X0 = [-0.003, 0.001, 0.003]
    Y0 = [-0.003, 0.001, -0.003]
    Z0 = [-0.003, 0.001, 0.003]
    sigma = 2e-6
    A = np.zeros_like(X)
    norm = 1.0 / np.sqrt((2 * np.pi) ** 3 * sigma**3)
    A += norm * np.exp(-((X - X0[0]) ** 2 + (Y - Y0[0]) ** 2 + (Z - Z0[0]) ** 2) / (2 * sigma))
    A -= norm * np.exp(-((X - X0[1]) ** 2 + (Y - Y0[1]) ** 2 + (Z - Z0[1]) ** 2) / (2 * sigma))
    A += norm * np.exp(-((X - X0[2]) ** 2 + (Y - Y0[2]) ** 2 + (Z - Z0[2]) ** 2) / (2 * sigma))

    # Fokker-Planck evolution generator
    F = v2fplanck(spin_system, parameters)
    F = inflate(F)

    # System trajectory
    traj = evolution(spin_system, F, [], A.ravel(order='F').reshape(-1, 1), 5e-5, 200, 'trajectory')

    # Convert trajectory to dense if sparse
    if hasattr(traj, 'toarray'):
        traj = traj.toarray()
    traj = np.real(traj)

    # Volume extents for plotting
    extents = [
        -parameters['dims'][0] / 2,
        parameters['dims'][0] / 2,
        -parameters['dims'][1] / 2,
        parameters['dims'][1] / 2,
        -parameters['dims'][2] / 2,
        parameters['dims'][2] / 2,
    ]

    # Plotting
    kfigure()
    for n in range(traj.shape[1]):
        vol_data = traj[:, n].reshape(parameters['npts'], order='F')
        volplot(vol_data, extents)
        kgrid()
        plt.draw()
        plt.pause(0.025)

    plt.show()

    spinach_capture(traj=traj)


if __name__ == '__main__':
    flow_test_3()
