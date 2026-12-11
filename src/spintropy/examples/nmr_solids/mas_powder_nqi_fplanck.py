"""
Powder magic angle spinning spectrum of a single quadrupolar
deuterium nucleus using Fokker-Planck theory. Perturbative cor-
rections to the rotating frame transformation are not applied.

Translated from mas_powder_nqi_fplanck.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, plot_1d, singlerot, spinach_capture, state
import matplotlib.pyplot as plt


def mas_powder_nqi_fplanck():
    """MAS powder NQI spectrum using Fokker-Planck theory."""

    # System specification
    sys = {'magnet': 9.4, 'isotopes': ['2H']}
    inter = {'coupling': {'eigs': [[np.array([-1e3, -2e3, 3e3])]], 'euler': [[[0.0, 0.0, 0.0]]]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 1000,
        'axis': [1, 1, 1],
        'max_rank': 17,
        'grid': 'leb_2ang_rank_17',
        'sweep': 2e4,
        'npoints': 512,
        'zerofill': 4096,
        'offset': 0,
        'spins': ['2H'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '2H'),
        'coil': state(spin_system, 'L+', '2H'),
        'verbose': 0,
    }

    # Simulation
    fid = singlerot(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_nqi_fplanck()
