"""
CLIP-HSQC spectrum of a C-H system in a liquid crystal
with a user-specified order matrix.

Translated from rdc_twospin.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, clip_hsqc, create, kfigure, liquid, plot_2d, scale_figure, spinach_capture

import matplotlib.pyplot as plt


def rdc_twospin():
    """CLIP-HSQC spectrum of a C-H system in a liquid crystal."""

    # Spin system parameters
    sys = {}
    sys['magnet'] = 5.9
    sys['isotopes'] = ['1H', '13C']
    inter = {}
    inter['zeeman'] = {'scalar': [5.0, 65.0]}
    inter['coupling'] = {'scalar': [[None, 140], [None, None]]}
    inter['coordinates'] = [[0.0, 0.0, 0.0], [0.6, 0.7, 0.8]]
    inter['order_matrix'] = [np.diag([1e-3, 2e-3, -3e-3])]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options
    sys['disable'] = ['colorbar']

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = [3000, 1000]
    parameters['offset'] = [4250, 1200]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['axis_units'] = 'ppm'
    parameters['needs'] = ['rdc']
    parameters['J'] = 140

    # Simulation
    fid = liquid(spin_system, clip_hsqc, parameters, 'nmr')

    # Apodisation
    fid['pos'] = apodisation(spin_system, fid['pos'], [['sqcos'], ['sqcos']])
    fid['neg'] = apodisation(spin_system, fid['neg'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_pos = fftshift(fft(fid['pos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid['neg'], parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    fid_states = f1_pos + np.conj(f1_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    rdc_twospin()
