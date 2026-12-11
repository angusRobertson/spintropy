"""
3D HCCH COSY experiment on a small protein fragment.

Translated from hcch_cosy_simple.m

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

from spintropy import apodisation, basis, create, hcch_cosy, kfigure, liquid, plot_3d, spinach_capture

import matplotlib.pyplot as plt


def hcch_cosy_simple():
    """3D HCCH COSY experiment on a small protein fragment."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['13C', '13C', '13C', '1H', '1H']
    sys['labels'] = ['C', 'CA', 'CB', 'HA', 'HB']

    # Interactions
    sys['magnet'] = 14.1
    inter = {}
    inter['zeeman'] = {'scalar': [180, 60, 40, 4, 2]}

    # J-couplings, spins indexed in the order of sys['labels']
    n = 5
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][1][2] = 35.0
    inter['coupling']['scalar'][0][2] = 0.3
    inter['coupling']['scalar'][0][1] = 55.0
    inter['coupling']['scalar'][2][4] = 130.0
    inter['coupling']['scalar'][3][4] = 7.0
    inter['coupling']['scalar'][2][3] = 6.0
    inter['coupling']['scalar'][1][3] = 140.0
    inter['coupling']['scalar'][0][3] = 4.0
    # Diagonal placeholder
    inter['coupling']['scalar'][4][4] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['J_ch'] = 140
    parameters['J_cc'] = 35
    parameters['delta'] = 1.1e-3
    parameters['sweep'] = [4000, 7500, 4000]
    parameters['spins'] = ['1H', '13C', '1H']
    parameters['offset'] = [2000, 7000, 2000]
    parameters['npoints'] = [64, 64, 64]
    parameters['zerofill'] = [256, 256, 256]
    parameters['decouple_f3'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, hcch_cosy, parameters, 'nmr')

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
    plot_3d(spin_system, np.imag(spectrum), parameters, 10, [0.05, 0.25, 0.05, 0.25], 2, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hcch_cosy_simple()
