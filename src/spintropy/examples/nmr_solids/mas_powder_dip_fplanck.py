"""
Spinning powder pulse-acquire experiment on a two-spin system
with a dipolar coupling using Fokker-Planck formalism:

    https://doi.org/10.1016/j.jmr.2016.07.005

Translated from mas_powder_dip_fplanck.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


@add_citation('Kuprov2016', 'Fokker-Planck formalism')
def mas_powder_dip_fplanck():
    """MAS powder dipolar spectrum using Fokker-Planck theory."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {'zeeman': {'scalar': [5.0, -2.0]}, 'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 3.9, 0.1])]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Pulse-acquire setup
    parameters = {
        'rate': 1000,
        'axis': [1, 1, 1],
        'max_rank': 17,
        'grid': 'leb_2ang_rank_17',
        'sweep': 2e4,
        'npoints': 512,
        'zerofill': 4096,
        'spins': ['1H'],
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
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
    mas_powder_dip_fplanck()
