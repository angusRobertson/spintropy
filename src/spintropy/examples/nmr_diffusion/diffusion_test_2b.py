"""
A standard diffusion equation solver with no spin dynamics
present. Non-uniform diffusion coefficient distribution.

Translated from diffusion_test_2b.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.io

from spintropy.demodata import demodata_path
import matplotlib.pyplot as plt

from spintropy import basis, create, evolution, kfigure, spinach_capture, v2fplanck
from spintropy.kernel.overloads.polyadic.inflate import inflate


def diffusion_test_2b():
    """Standard 2D diffusion solver, non-uniform diffusion coefficient."""

    # Load the phantom
    mat_data = scipy.io.loadmat(demodata_path('mat', 'phantom_a.mat'))
    R1 = mat_data['R1']

    # Ghost spin
    sys = {'magnet': 0, 'isotopes': ['G']}

    # No spin interactions
    inter = {'zeeman': {'matrix': [None]}, 'coupling': {'matrix': [[None]]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry
    parameters = {}
    parameters['dims'] = [0.02, 0.02]
    parameters['npts'] = [108, 90]
    parameters['deriv'] = ['period', 7]

    # 2D flow parameters
    parameters['u'] = np.zeros(parameters['npts'])
    parameters['v'] = np.zeros(parameters['npts'])

    # 2D diffusion tensor field (non-uniform, quadratic increase
    # of the diffusion coefficient from left to right)
    quad_profile = np.outer(np.ones(parameters['npts'][0]), np.linspace(0, 1, parameters['npts'][1]) ** 2)
    parameters['dxx'] = 5e-5 * quad_profile
    parameters['dxy'] = np.zeros(parameters['npts'])
    parameters['dyx'] = np.zeros(parameters['npts'])
    parameters['dyy'] = 5e-5 * quad_profile

    # Diffusion and flow generator
    F = v2fplanck(spin_system, parameters)
    F = inflate(F)

    # Timing parameters
    timestep = 5e-4
    nsteps = 200

    # System trajectory (flatten R1 in column-major order)
    traj = evolution(spin_system, F, [], R1.ravel(order='F').reshape(-1, 1), timestep, nsteps, 'trajectory')

    # Plotting
    kfigure()
    ax = plt.gca()
    for n in range(nsteps):
        ax.clear()
        ax.imshow(
            np.real(traj[:, n]).reshape(108, 90, order='F'),
            aspect='auto',
            origin='upper',
            extent=(0.5, 90.5, 108.5, 0.5),
        )
        plt.draw()
        plt.pause(0.025)

    plt.show()

    spinach_capture(traj=traj)


if __name__ == '__main__':
    diffusion_test_2b()
