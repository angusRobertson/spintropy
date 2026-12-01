"""
Non-linear reaction kinetics in a situation when there is no
hydrodynamics, diffusion, or spin dynamics. This is intended
as a stepping stone to the more complicated cases in the same
directory of the Spinach example set.

Translated from plain_reaction.m

Calculation time: seconds.

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import bootstrap, iserstep, kfigure, kgrid, klegend, kxlabel, kylabel, spinach_capture
from spintropy.kernel.backend import to_cpu


def plain_reaction():
    """Non-linear reaction kinetics without spatial or spin dynamics."""

    # No spin system here
    spin_system = bootstrap()

    # Rate constants, mol/(L*s): k1 towards exo, k2 towards endo
    k1 = 0.5
    k2 = 0.1

    # Cycloaddition reaction generator, including solvent
    def K(t, x):
        return 1j * np.array(
            [
                [-k1 * x[1] - k2 * x[1], 0, 0, 0, 0],
                [0, -k1 * x[0] - k2 * x[0], 0, 0, 0],
                [0, k1 * x[0], 0, 0, 0],
                [0, k2 * x[0], 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )

    # Kinetic time grid, 20 seconds
    nsteps = 200
    tmax = 20
    dt = tmax / nsteps
    time_axis = np.linspace(0, tmax, nsteps + 1)

    # Preallocate concentration trajectory
    x = np.zeros((5, nsteps + 1))

    # Initial concentrations, mol/L
    x[:, 0] = [0.6, 0.5, 0.0, 0.0, 18.1]

    # Concentration dynamics
    # DIV: 92d2c3f33266dea8ae4c74
    for n in range(nsteps):
        x[:, n + 1] = to_cpu(iserstep(spin_system, [K, n * dt, 'LG4'], x[:, n], dt))

    # Plot concentrations, excluding solvent
    kfigure()
    for k in range(4):
        plt.plot(time_axis, np.real(x[k, :]))
    plt.xlim([time_axis[0], time_axis[-1]])
    plt.gca().set_ymargin(0.07)
    kgrid()
    kxlabel('time, seconds')
    kylabel('concentration, mol/L')
    klegend(
        ['cyclopentadiene', 'acrylonitrile', 'endo-norbornene carbonitrile', 'exo-norbornene carbonitrile'],
        loc='best',
    )
    plt.show()

    spinach_capture(time_axis=time_axis, x=x)


if __name__ == '__main__':
    plain_reaction()
