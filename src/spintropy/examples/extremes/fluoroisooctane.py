"""
A deliberately adversarial example from Art Bochevarov at
Schodinger Inc. In this case, IK-2 approximation in Liou-
ville space generates an exceedingly large basis set; the
calculation must instead be performed in Hilbert space
with permutation symmetry factorisation.

Translated from fluoroisooctane.m

Calculation time: hours.

MATLAB implementation author(s):

    art.bochevarov@schrodinger.com
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def fluoroisooctane():
    """1H NMR spectrum of fluoroisooctane in Hilbert space with permutation symmetry."""

    # Magnet induction
    sys = {}
    sys['magnet'] = 11.74

    # Isotopes
    # fmt: off
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H',
                       '1H', '1H', '1H', '1H', '19F', '1H',
                       '1H', '1H', '1H', '1H', '1H', '1H']
    # fmt: on

    # Chemical shifts
    inter = {}
    # fmt: off
    inter['zeeman'] = {'scalar': [0.994, 0.994, 0.994,
                                  0.994, 0.994, 0.994,
                                  0.994, 0.994, 0.994,
                                  4.165, 0.000, 1.938,
                                  1.039, 1.039, 1.039,
                                  1.062, 1.062, 1.062]}
    # fmt: on

    # Larger J-couplings
    n_spins = 18
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    inter['coupling']['scalar'][9][10] = 48.2
    inter['coupling']['scalar'][10][11] = 23.6
    inter['coupling']['scalar'][9][11] = 6.5
    inter['coupling']['scalar'][11][12] = 6.0
    inter['coupling']['scalar'][11][13] = 6.0
    inter['coupling']['scalar'][11][14] = 6.0
    inter['coupling']['scalar'][11][15] = 6.0
    inter['coupling']['scalar'][11][16] = 6.0
    inter['coupling']['scalar'][11][17] = 6.0

    # Smaller J-couplings, tert-butyl
    for i in range(0, 9):
        inter['coupling']['scalar'][i][10] = 1.0

    # Smaller J-couplings, isopropyl
    for i in range(12, 18):
        inter['coupling']['scalar'][i][10] = 1.0

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1290
    parameters['sweep'] = 2000
    parameters['npoints'] = 4096
    parameters['zerofill'] = 8192
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['gauss', 6]])

    # Fourier transform
    spectrum = np.real(fftshift(fft(fid, parameters['zerofill'])))

    # Plotting
    # DIV: bacd68dcac0e4044ab069f
    kfigure()
    plot_1d(spin_system, spectrum, parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    fluoroisooctane()
