"""
Powder magic angle spinning spectrum (rotor-synchronized detection)
of a single quadrupolar 14N nucleus using 1D Fokker-Planck equation
and a spherical grid. The calculation accounts for the second-order
quadrupolar shift and lineshape by applying numerical second order
corrections to the rotating frame transformation.

Translated from rframe_nqi_fplanck.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, eeqq2nqi, kfigure, plot_1d, singlerot, spinach_capture, state
import matplotlib.pyplot as plt


def rframe_nqi_fplanck():
    """MAS spectrum of quadrupolar 14N with rotating frame corrections."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(3.06e6, 0.40, 1, np.array([0, 0, 0]))

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['trajlevel', 'krylov']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 50000,
        'axis': [1, 1, 1],
        'max_rank': 85,
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': 50000,
        'npoints': 256,
        'zerofill': 1024,
        'offset': 18000,
        'spins': ['14N'],
        'rframes': [['14N', 2]],
        'axis_units': 'Hz',
        'rho0': state(spin_system, 'L+', '14N'),
        'coil': state(spin_system, 'L+', '14N'),
        'verbose': 0,
    }

    # Simulation
    fid = singlerot(spin_system, acquire, parameters, 'labframe')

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
    rframe_nqi_fplanck()
