"""
CT-COSY of three spin system.

Translated from ct_cosy_three_spin.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.wright@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, create, ct_cosy, kfigure, liquid, plot_2d, scale_figure, spinach_capture

import matplotlib.pyplot as plt


def ct_cosy_three_spin():
    """CT-COSY of three spin system."""

    # Spin system and interactions
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [2.70, 4.10, 6.50]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][2] = 8
    inter['coupling']['scalar'][0][2] = 4
    inter['coupling']['scalar'][2][2] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 2700
    parameters['sweep'] = [3500, 3500]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, ct_cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_cosy_three_spin()
