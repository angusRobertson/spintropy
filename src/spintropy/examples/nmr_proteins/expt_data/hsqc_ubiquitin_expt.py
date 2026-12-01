"""
Experimental HSQC spectrum of human ubiquitin.

Translated from hsqc_ubiquitin_expt.m

MATLAB implementation author(s):

    Donghan Lee (Max Planck Institute)
    Ilya Kuprov (University of Southampton)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import scipy.io

from spintropy.demodata import demodata_path
from spintropy import apodisation, kfigure, plot_2d, scale_figure, spinach_capture

import matplotlib.pyplot as plt


def hsqc_ubiquitin_expt():
    """Experimental HSQC spectrum of human ubiquitin."""

    # Load the file
    mat_data = scipy.io.loadmat(demodata_path('expt', 'hsqc_ubiquitin_expt.mat'))
    fid = mat_data['fid']

    # Build minimal spin_system for plotting
    spin_system = {}
    spin_system['inter'] = {'magnet': 11.7395}
    spin_system['sys'] = {'disable': ['colorbar'], 'output': 1}

    # Parameters
    parameters = {}
    parameters['zerofill'] = [1024, 1024]
    parameters['sweep'] = [2000, 4000]
    parameters['offset'] = [-5870, 3753]
    parameters['spins'] = ['15N', '1H']
    parameters['axis_units'] = 'ppm'

    # Phasing
    phase_f1 = np.exp(-1j * 0.7)

    # Apodisation
    fid_pos = apodisation(None, fid['pos'].item(), [['cos'], ['cos']]) * phase_f1
    fid_neg = apodisation(None, fid['neg'].item(), [['cos'], ['cos']]) * phase_f1

    # F2 Fourier transform
    f1_pos = fftshift(fft(fid_pos, parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid_neg, parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    fid_states = f1_pos + np.conj(f1_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)

    # Flip both dimensions
    spectrum = np.flip(np.flip(spectrum, axis=0), axis=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, -np.imag(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hsqc_ubiquitin_expt()
