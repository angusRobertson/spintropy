"""
Experimental NOESY spectrum of human ubiquitin.

Translated from noesy_ubiquitin_expt.m

MATLAB implementation author(s):

    Donghan Lee (Max Planck Institute)
    Ilya Kuprov (University of Southampton)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.io

from spintropy.demodata import demodata_path
from spintropy import kfigure, plot_2d, scale_figure, spinach_capture

import matplotlib.pyplot as plt


def noesy_ubiquitin_expt():
    """Experimental NOESY spectrum of human ubiquitin."""

    # Magnet field
    spin_system = {}
    spin_system['inter'] = {'magnet': 21.1356}
    spin_system['sys'] = {'disable': ['colorbar'], 'output': 1}

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 4250
    parameters['sweep'] = 10815
    parameters['zerofill'] = [1024, 1024]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Load data
    mat_data = scipy.io.loadmat(demodata_path('expt', 'noesy_ubiquitin_expt.mat'))
    spectrum = mat_data['spectrum']

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, spectrum, parameters, 20, [1e-5, 50e-5, 1e-5, 50e-5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noesy_ubiquitin_expt()
