"""
Powder magic angle spinning spectrum of a single anisotropically shielded
proton spin using a Floquet theory based formalism.

Translated from mas_powder_csa_floquet.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, floquet, kfigure, plot_1d, spinach_capture, state
import matplotlib.pyplot as plt


def mas_powder_csa_floquet():
    """MAS powder CSA spectrum using Floquet theory."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {
        'zeeman': {'eigs': [np.array([-2, -2, 4]) - 5, np.array([-1, -3, 4]) + 5], 'euler': [[0, 0, 0], [0, 0, 0]]}
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 500,
        'axis': [1, 1, 1],
        'max_rank': 17,
        'grid': 'leb_2ang_rank_17',
        'sweep': 2e4,
        'npoints': 512,
        'zerofill': 4096,
        'offset': 0,
        'spins': ['1H'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'verbose': 0,
    }

    # Simulation
    fid = floquet(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_csa_floquet()
