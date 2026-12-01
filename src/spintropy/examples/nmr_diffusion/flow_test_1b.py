"""
A standard diffusion and flow equation solver with no spin
dynamics present and periodic boundary condition. Diffusion
coefficient increases quadratically from left to right.

Translated from flow_test_1b.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, evolution, kfigure, kgrid, kxlabel, kylabel, spinach_capture, v2fplanck
from spintropy.kernel.overloads.polyadic.inflate import inflate


def flow_test_1b():
    """1D diffusion and flow with quadratically varying diffusion coefficient."""

    # Ghost spin
    sys = {'magnet': 0, 'isotopes': ['G']}

    # No spin interactions
    inter = {'zeeman': {'matrix': [None]}, 'coupling': {'matrix': [[None]]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry
    parameters = {}
    parameters['dims'] = 0.02
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 7]

    # Diffusion and flow parameters (diffusion increases
    # quadratically from left to right)
    parameters['u'] = 0.3 * np.ones((parameters['npts'], 1))
    parameters['dxx'] = 5e-5 * (np.linspace(0, 1, parameters['npts']) ** 2).reshape(-1, 1)

    # Diffusion and flow generator
    F = v2fplanck(spin_system, parameters)
    F = inflate(F)

    # Initial condition (Gaussian peak near left side)
    rho = np.exp(-0.125 * (np.arange(1, 101) - 20) ** 2).reshape(-1, 1)

    # Timing parameters
    timestep = 5e-4
    nsteps = 70

    # System trajectory
    traj = evolution(spin_system, F, [], rho, timestep, nsteps, 'trajectory')

    # Physically correct X axis
    x_axis = np.linspace(-parameters['dims'] / 2, parameters['dims'] / 2, int(np.asarray(parameters['npts']).flat[0]))

    # Plotting
    kfigure()
    ax = plt.gca()
    for n in range(nsteps):
        ax.clear()
        ax.plot(x_axis, traj[:, n])
        kgrid(ax=ax)
        kxlabel('sample coordinate, m', ax=ax)
        kylabel('concentration', ax=ax)
        ax.set_xlim(-parameters['dims'] / 2, parameters['dims'] / 2)
        ax.set_ylim(0, 1)
        plt.draw()
        plt.pause(0.025)

    plt.show()

    spinach_capture(x_axis=x_axis, traj=traj)


if __name__ == '__main__':
    flow_test_1b()
