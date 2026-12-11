"""
Powder magic angle spinning spectrum of a pair of dipole-coupled
quadrupolar nuclei; this is apparently something that other simu-
lation packages cannot do. Parameters from Jeongjae Lee.

Translated from mas_powder_dd_nqi.m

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
    apodisation,
    basis,
    castep2nqi,
    create,
    kfigure,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


def mas_powder_dd_nqi():
    """MAS spectrum of dipole-coupled quadrupolar nuclei."""

    # System specification
    sys = {'magnet': 9.4, 'isotopes': ['23Na', '17O']}

    # Interactions
    inter = {'coordinates': [np.array([2.602, 8.750, 3.651]), np.array([4.401, 10.184, 4.371])]}
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][0] = castep2nqi(
        np.array([[-0.0497, 0.0520, -0.0019], [0.0520, 0.0315, 0.0027], [-0.0019, 0.0027, 0.0182]]), +0.1040, 3 / 2
    )
    inter['coupling']['matrix'][1][1] = castep2nqi(
        np.array([[0.1580, 0.0340, -0.5562], [0.0340, -0.6005, 0.0586], [-0.5562, 0.0586, 0.4425]]), -0.0258, 5 / 2
    )

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 100000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 30,
        'grid': 'rep_2ang_200pts_sph',
        'sweep': 5e6,
        'npoints': 1024,
        'zerofill': 4096,
        'offset': 0,
        'spins': ['17O'],
        'decouple': [],
        'axis_units': 'MHz',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '17O'),
        'coil': state(spin_system, 'L+', '17O'),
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
    mas_powder_dd_nqi()
