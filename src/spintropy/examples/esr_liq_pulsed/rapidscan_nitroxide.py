"""
Rapid scan ESR spectrum of a nitroxide radical.

Translated from rapidscan_nitroxide.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, kfigure, kgrid, kxlabel, kylabel, rapidscan, spinach_capture


def rapidscan_nitroxide():
    """Rapid scan ESR spectrum of a nitroxide radical."""

    # Centre field
    sys = {'magnet': 3.5}

    # Spin system properties
    sys['isotopes'] = ['14N', 'E']
    inter = {'zeeman': {'matrix': [None, None]}}
    inter['zeeman']['matrix'][0] = np.zeros((3, 3))
    inter['zeeman']['matrix'][1] = np.array(
        [[2.0104, 0.0000, 0.0001], [0.0000, 2.0064, 0.0000], [0.0001, 0.0000, 2.0021]]
    )
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][1] = np.array([[0.6178, 0, 0.3161], [0, 0.5633, 0], [0.3161, 0, 4.1115]]) * 1e7
    inter['coupling']['matrix'][1][0] = np.array([[0.6178, 0, 0.3161], [0, 0.5633, 0], [0.3161, 0, 4.1115]]) * 1e7

    # Simulation parameters
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'dibari'
    inter['temperature'] = 100
    inter['tau_c'] = [2e-11]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {'mw_pwr': 2 * np.pi * 1e3, 'sweep': [-0.011, -0.003], 'nsteps': 500, 'timestep': 1e-8}

    # Run the experiment
    x_axis, spectrum = rapidscan(spin_system, parameters)

    # Plot the result
    kfigure()
    plt.plot(x_axis, np.real(spectrum))
    kgrid()
    kxlabel('Magnetic induction, T')
    plt.xlim([x_axis[0], x_axis[-1]])
    kylabel('Signal intensity, a.u.')
    plt.show()

    spinach_capture(x_axis=x_axis, spectrum=spectrum)


if __name__ == '__main__':
    rapidscan_nitroxide()
