"""
Static powder pulse-acquire experiment on a two-spin system
with a dipolar coupling.

Translated from static_powder_dip.m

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


def static_powder_dip():
    """Static powder pulse-acquire with dipolar coupling."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {'zeeman': {'scalar': [5.0, -2.0]}, 'coordinates': [np.array([0, 0, 0]), np.array([0, 3.9, 0.1])]}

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
        'offset': 1000,
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': 12000,
        'npoints': 128,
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
    static_powder_dip()
