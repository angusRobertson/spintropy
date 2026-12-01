"""
Two-spin static CSA powder pattern.

Translated from static_powder_csa.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, plot_1d, powder, spinach_capture, state
import matplotlib.pyplot as plt


def static_powder_csa():
    """Two-spin static CSA powder pattern."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {
        'zeeman': {'eigs': [np.array([-2, -2, 4]) - 5, np.array([-1, -3, 4]) + 5], 'euler': [[0, 0, 0], [0, 0, 0]]}
    }

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['1H'],
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'decouple': [],
        'offset': 0,
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': 15000,
        'npoints': 256,
        'zerofill': 512,
        'axis_units': 'ppm',
        'invert_axis': 1,
        'verbose': 0,
    }

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    static_powder_csa()
