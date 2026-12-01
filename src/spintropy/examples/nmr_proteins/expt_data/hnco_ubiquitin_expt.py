"""
Experimental HNCO spectrum of human ubiquitin.

Translated from hnco_ubiquitin_expt.m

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
from spintropy import apodisation, kfigure, plot_3d, spinach_capture

import matplotlib.pyplot as plt


def hnco_ubiquitin_expt():
    """Experimental HNCO spectrum of human ubiquitin."""

    # Data loading and truncation
    mat_data = scipy.io.loadmat(demodata_path('expt', 'hnco_ubiquitin_expt.mat'))
    fid = mat_data['fid']
    fid = fid[:64, :, :]

    # Apodisation
    fid = apodisation(None, fid, [['cos'], ['cos'], ['cos']])

    # F3 processing
    fid = fft(fid, 256, axis=0)
    fid = fid * np.exp(-1j * 0.75)

    # F2 processing
    fid = np.real(fid[:, 0::2, :]) + 1j * np.real(fid[:, 1::2, :])
    fid = fft(fid, 256, axis=1)

    # F1 processing
    fid = np.real(fid[:, :, 0::2]) - 1j * np.real(fid[:, :, 1::2])
    spectrum = fft(fid, 256, axis=2)

    # Window shifting
    spectrum = np.transpose(spectrum, (2, 1, 0))
    spectrum = fftshift(spectrum, axes=0)
    spectrum = fftshift(spectrum, axes=1)
    spectrum = fftshift(spectrum, axes=2)

    # Baseline correction
    spectrum = spectrum - spectrum[-1, -1, -1]

    # Water signal elimination
    spectrum[:, :, :40] = 0

    # Parameters
    spin_system = {}
    spin_system['inter'] = {'magnet': 11.7395}
    spin_system['sys'] = {'disable': ['colorbar'], 'output': 1}
    parameters = {}
    parameters['spins'] = ['15N', '13C', '1H']
    parameters['offset'] = [-5870, 22164, 3653]
    parameters['sweep'] = [2000, 1500, 3000]
    parameters['zerofill'] = [256, 256, 256]
    parameters['npoints'] = [64, 64, 64]
    parameters['axis_units'] = 'ppm'

    # Plotting
    kfigure()
    plot_3d(spin_system, np.real(spectrum), parameters, 10, [0.2, 0.9, 0.2, 0.9], 2, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hnco_ubiquitin_expt()
