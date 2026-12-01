"""
Probability density sloshing around a harmonic oscillator
in the presence of a gravitational pull towards the left.

Translated from slosh_test_2.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

from spintropy import kfigure, kgrid, kxlabel, kylabel, oscillator, spinach_capture


def slosh_test_2():
    """Probability density sloshing with gravitational pull."""

    # Set oscillator parameters: force constant in N/m, mass in kg, box size in m, gravity in m/s^2
    parameters = {}
    parameters['frc_cnst'] = 2e3
    parameters['par_mass'] = 1.00
    parameters['box_size'] = 2.00
    parameters['n_points'] = 100
    parameters['grv_cnst'] = 250

    # Get the Hamiltonian
    H, _, xgrid = oscillator(parameters)

    # Get the initial state (Gaussian near centre)
    psi = np.exp(-50 * (xgrid - 0.1) ** 2)

    # Get the propagator
    P = expm(-1j * H.toarray() * 0.001)

    # Run the evolution
    kfigure()
    ax = plt.gca()
    xgrid_flat = xgrid.flatten()
    potential = xgrid_flat**2
    for n in range(1000):
        ax.clear()
        ax.plot(xgrid_flat, np.abs(psi.flatten()) + potential, 'r-')
        ax.plot(xgrid_flat, potential, 'b-')
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, 1.5)
        kxlabel('particle coordinate, m', ax=ax)
        kylabel('probability density, a.u.', ax=ax)
        kgrid(ax=ax)
        plt.draw()
        plt.pause(0.001)

        # Propagate one step
        psi = P @ psi

    plt.show()

    spinach_capture(psi=psi)


if __name__ == '__main__':
    slosh_test_2()
