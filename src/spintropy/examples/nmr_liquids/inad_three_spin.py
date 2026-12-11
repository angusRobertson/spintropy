"""
INADEQUATE spectrum of a three-spin system with J-coupling between
two spins only. The sequence selects double-quantum coherence
from coupled 13C pairs and converts it back for detection.

Translated from inad_three_spin.m

Calculation time: seconds

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, inadequate, kfigure, liquid, plot_1d, spinach_capture

import matplotlib.pyplot as plt


def inad_three_spin():
    """INADEQUATE spectrum of a three-spin system."""

    # Magnet field
    sys = {}
    sys['magnet'] = 9.4

    # Spin system and interactions
    sys['isotopes'] = ['13C', '13C', '13C']
    inter = {}
    inter['zeeman'] = {'scalar': [10, 15, 20]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 55
    inter['coupling']['scalar'][2][2] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['13C']
    parameters['J'] = 55
    parameters['decouple'] = []
    parameters['offset'] = 1800
    parameters['sweep'] = 5000
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'ppm'

    # Simulation
    fid = liquid(spin_system, inadequate, parameters, 'nmr')

    # Processing
    fid = apodisation(spin_system, fid, [['exp', 5]])
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    inad_three_spin()
