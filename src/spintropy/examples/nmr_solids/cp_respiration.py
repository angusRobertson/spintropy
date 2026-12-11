"""
1H-13C RESPIRATION-CP experiment in the doubly rotating frame.
Magic angle spinning simulation using Fokker-Planck formalism.

Translated from cp_respiration.m

Calculation time: seconds

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kfigure, plot_1d, respiration, singlerot, spinach_capture, state
import matplotlib.pyplot as plt


def cp_respiration():
    """1H-13C RESPIRATION-CP under MAS."""

    # Magnet field
    sys = {'magnet': 11.7}

    # System specification
    sys['isotopes'] = ['1H', '13C']
    inter = {'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 2.00])]}

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'rate': 20000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 8,
        'spins': ['1H', '13C'],
        'rho0': state(spin_system, 'Lx', '1H'),
        'coil': state(spin_system, 'L+', '13C'),
        'grid': 'rep_2ang_100pts_sph',
        'npoints': 512,
        'zerofill': 16384,
        'axis_units': 'kHz',
        'sweep': 40000,
        'nloops': 16,
        'theta': np.pi / 20,
    }

    # Simulation
    fid = singlerot(spin_system, respiration, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    parameters['spins'] = ['13C']
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cp_respiration()
