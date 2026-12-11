"""
Two-site position exchange for a deuterium nucleus. The sites
differ in the chemical shift and the orientation of the quad-
rupolar tensor.

Translated from mas_exchange_1.m

Calculation time: seconds.

MATLAB implementation author(s):

    umitakbey@gmail.com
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
    create,
    kfigure,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
    weblab2nqi,
)

import matplotlib.pyplot as plt


def mas_exchange_1():
    """2H MAS with two-site position exchange."""

    # System specification
    sys = {'magnet': 9.4}

    # Spin system
    sys['isotopes'] = ['2H', '2H']

    # Quadrupolar interactions
    Q1, Q2 = weblab2nqi(0.16e6, 0.1, 1, 0, np.arccos(1.0 / 3.0), 2 * np.pi / 3)
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = Q1
    inter['coupling']['matrix'][1][1] = Q2

    # Chemical shifts
    inter['zeeman'] = {'scalar': [0.0, 3.0]}

    # Chemical exchange
    inter['chem'] = {
        'parts': [[0], [1]],
        'rates': np.array([[-2e4, 2e4], [2e4, -2e4]], dtype=float),
        'concs': [1.0, 1.0],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['2H'],
        'rho0': state(spin_system, 'L+', '2H', 'chem'),
        'coil': state(spin_system, 'L+', '2H'),
        'decouple': [],
        'offset': 0,
        'sweep': 0.4e6,
        'npoints': 1024,
        'zerofill': 1024,
        'axis_units': 'Hz',
        'invert_axis': 1,
        'grid': 'rep_2ang_200pts_sph',
        'rate': 25000,
        'axis': [1, 1, 1],
        'max_rank': 12,
    }

    # Acquisition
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
    mas_exchange_1()
