"""
Rotor-synchronous MQMAS spectrum of a 87Rb compound, transmitter set to the
isotropic chemical shift.

Translated from mqmas_nqi.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import (
    apodisation,
    basis,
    create,
    eeqq2nqi,
    kfigure,
    mqmas,
    plot_2d,
    scale_figure,
    singlerot,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


def mqmas_nqi():
    """Rotor-synchronous MQMAS spectrum of 87Rb."""

    # System specification: just the NQI
    sys = {'magnet': 9.4, 'isotopes': ['87Rb']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(5e6, 0.50, 3 / 2, np.array([0, 0, 0]))

    # Formalism and basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 62.5e3,
        'axis': [1, 1, 1],
        'max_rank': 7,
        'grid': 'rep_2ang_1600pts_sph',
        'npoints': [128, 128],
        'zerofill': [256, 256],
        'offset': 0,
        'spins': ['87Rb'],
        'rframes': [['87Rb', 2]],
        'mq_order': 3,
        'axis_units': 'ppm',
        'rho0': state(spin_system, 'Lz', '87Rb'),
        'coil': state(spin_system, 'L+', '87Rb'),
        'pulse_amp': 2 * np.pi * np.array([250e3, 250e3]),
        'pulse_dur': [2e-6, 1e-6],
    }
    parameters['sweep'] = parameters['rate']

    # Simulation
    fid = singlerot(spin_system, mqmas, parameters, 'labframe')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.05, 0.5, 0.05, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mqmas_nqi()
