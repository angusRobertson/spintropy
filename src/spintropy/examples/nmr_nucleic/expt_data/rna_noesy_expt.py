"""
Experimental NOESY spectrum of the Harvard RNA.

Calculation time: seconds

Shunsuke Imai
Scott Robson
Gerhard Wagner
Zenawi Welderufael

Translated from rna_noesy_expt.m

MATLAB implementation author(s):

    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import kfigure, plot_2d, scale_figure, spinach_capture


def rna_noesy_expt():
    """Experimental NOESY spectrum of the Harvard RNA."""

    # Magnet field
    spin_system = {'inter': {'magnet': 17.62}, 'sys': {'disable': {}, 'output': 1}}

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 3473
    parameters['sweep'] = [7500.00, 7496.252]
    parameters['zerofill'] = [1024, 4096]
    parameters['spins'] = ['1H', '1H']
    parameters['axis_units'] = 'ppm'

    # Load data
    mat_data = loadmat(demodata_path('expt', 'rna_noesy_expt.mat'))
    spec_expt = mat_data['spec_expt']

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, -spec_expt, parameters, 20, [0.001, 0.05, 0.001, 0.05], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spec_expt=spec_expt)


if __name__ == '__main__':
    rna_noesy_expt()
