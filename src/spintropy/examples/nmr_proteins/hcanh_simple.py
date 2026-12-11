"""
A minimal example of H(CA)NH pulse sequence simulation.

Translated from hcanh_simple.m

Calculation time: seconds.

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, hcanh, kfigure, liquid, plot_3d, spinach_capture

import matplotlib.pyplot as plt


def hcanh_simple():
    """A minimal example of H(CA)NH pulse sequence simulation."""

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Spin system
    sys['isotopes'] = ['15N', '13C', '1H', '13C', '1H']
    sys['labels'] = ['N', 'CA', 'H', 'C', 'HA']

    # Interactions
    inter = {}
    inter['zeeman'] = {'scalar': [110, 60, 8, 180, 4]}

    # J-couplings, spins indexed in the order of sys['labels']
    n = 5
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][2] = 92
    inter['coupling']['scalar'][0][1] = 11
    inter['coupling']['scalar'][0][3] = 15
    inter['coupling']['scalar'][0][4] = 1
    inter['coupling']['scalar'][1][3] = 55
    inter['coupling']['scalar'][1][2] = 2
    inter['coupling']['scalar'][1][4] = 140
    inter['coupling']['scalar'][2][3] = 4
    inter['coupling']['scalar'][2][4] = 8
    inter['coupling']['scalar'][3][4] = 4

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
    parameters['spins'] = ['1H', '15N', '1H']
    parameters['sweep'] = [5000, 3000, 5000]
    parameters['offset'] = [3600, -6600, 3600]
    parameters['npoints'] = [64, 64, 64]
    parameters['zerofill'] = [256, 256, 256]
    parameters['axis_units'] = 'ppm'

    # Simulation
    fid = liquid(spin_system, hcanh, parameters, 'nmr')

    # Apodisation
    for name in fid:
        fid[name] = apodisation(spin_system, fid[name], [['sqcos'], ['sqcos'], ['sqcos']])

    # F3 Fourier transform
    f3_pos_pos = fftshift(fft(fid['pos_pos'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_pos_neg = fftshift(fft(fid['pos_neg'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_neg_pos = fftshift(fft(fid['neg_pos'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_neg_neg = fftshift(fft(fid['neg_neg'], n=parameters['zerofill'][2], axis=2), axes=2)

    # Absorption part of F3 signal
    f3_pos = f3_pos_pos + np.conj(f3_neg_neg)
    f3_neg = f3_neg_pos + np.conj(f3_pos_neg)

    # F2 Fourier transform
    f3f2_pos = fftshift(fft(f3_pos, n=parameters['zerofill'][1], axis=1), axes=1)
    f3f2_neg = fftshift(fft(f3_neg, n=parameters['zerofill'][1], axis=1), axes=1)

    # Absorption part of F2 signal
    f3f2 = f3f2_pos + np.conj(f3f2_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(f3f2, n=parameters['zerofill'][0], axis=0), axes=0)

    # Plotting
    kfigure()
    plot_3d(spin_system, np.real(spectrum), parameters, 10, [0.05, 0.5, 0.05, 0.5], 2, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hcanh_simple()
