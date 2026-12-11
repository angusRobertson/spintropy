"""
1H NMR spectrum of valine. Uses the fully symmetric
irreducible representation of the S3(x)S3 group.

Translated from symmetry_3.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def symmetry_3():
    """1H NMR spectrum of valine with S3(x)S3 permutation symmetry."""

    # System specification
    sys = {}
    sys['magnet'] = 11.7
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H']

    inter = {}
    inter['zeeman'] = {'scalar': [3.5950, 2.2580, 1.0270, 1.0270, 1.0270, 0.9760, 0.9760, 0.9760]}
    inter['coupling'] = {'scalar': [[None] * 8 for _ in range(8)]}
    inter['coupling']['scalar'][0][1] = 4.34
    inter['coupling']['scalar'][1][2] = 7.00
    inter['coupling']['scalar'][1][3] = 7.00
    inter['coupling']['scalar'][1][4] = 7.00
    inter['coupling']['scalar'][1][5] = 7.00
    inter['coupling']['scalar'][1][6] = 7.00
    inter['coupling']['scalar'][1][7] = 7.00
    inter['coupling']['scalar'][7][7] = 0.00

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_spins'] = [[2, 3, 4], [5, 6, 7]]
    bas['sym_group'] = ['S3', 'S3']

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1000
    parameters['sweep'] = 2500
    parameters['npoints'] = 8192
    parameters['zerofill'] = 65536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    symmetry_3()
