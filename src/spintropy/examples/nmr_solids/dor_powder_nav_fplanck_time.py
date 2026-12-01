"""
Double angle spinning spectrum of N-acetylvaline 14N nucleus
using 1D Fokker-Planck equation and a spherical grid. The cal-
culation includes the second-order quadrupolar shift and the
third-order lineshape. Time-domain detection.

Note: slower spinning rates and larger NQIs require larger
      ranks and spherical grids. At the moment the spinning
      frequencies are set artificially too high to reduce
      the simulation time in this example.

Translated from dor_powder_nav_fplanck_time.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, basis, create, doublerot, eeqq2nqi, kfigure, plot_1d, spinach_capture, state
import matplotlib.pyplot as plt


def dor_powder_nav_fplanck_time():
    """DOR spectrum of 14N with time-domain detection."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(3.21e6, 0.27, 1, np.array([0, 0, 0]))

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 2e3

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate_outer': 1e6,
        'rate_inner': 5e6,
        'rank_outer': 7,
        'rank_inner': 4,
        # Outer and inner rotor axes, at 54.74 and 30.56 degrees
        'axis_outer': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'axis_inner': [np.sqrt(20 - 2 * np.sqrt(30)), 0, np.sqrt(15 + 2 * np.sqrt(30))],
        'grid': 'rep_2ang_100pts_oct',
        'sweep': 1e5,
        'npoints': 256,
        'zerofill': 1024,
        'spins': ['14N'],
        'axis_units': 'kHz',
        'rho0': state(spin_system, 'L+', '14N'),
        'coil': state(spin_system, 'L+', '14N'),
        'rframes': [['14N', 3]],
        'verbose': 0,
    }

    # Simulation
    fid = doublerot(spin_system, acquire, parameters, 'labframe')

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    dor_powder_nav_fplanck_time()
