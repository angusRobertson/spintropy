"""
Zero-field NMR spectroscopy - benzene with one 13C
nucleus. Set to reproduce Figure 2 from

    https://doi.org/10.1016/j.jmr.2017.08.016

Translated from zero_field_benzene.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, zerofield

import matplotlib.pyplot as plt


@add_citation('Wilzewski2017', 'Zero- to ultralow-field NMR couplings')
def zero_field_benzene():
    """Zero-field NMR spectroscopy of benzene with one 13C."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 0

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '13C']

    # Interactions
    inter = {}
    inter['coupling'] = {'scalar': [[None] * 7 for _ in range(7)]}
    inter['coupling']['scalar'][0][6] = 158.363
    inter['coupling']['scalar'][1][6] = 1.136
    inter['coupling']['scalar'][2][6] = 7.609
    inter['coupling']['scalar'][3][6] = -1.285
    inter['coupling']['scalar'][4][6] = 7.609
    inter['coupling']['scalar'][5][6] = 1.136
    inter['coupling']['scalar'][0][1] = 7.534
    inter['coupling']['scalar'][0][2] = 1.381
    inter['coupling']['scalar'][0][3] = 0.658
    inter['coupling']['scalar'][0][4] = 1.381
    inter['coupling']['scalar'][0][5] = 7.534
    inter['coupling']['scalar'][1][2] = 7.543
    inter['coupling']['scalar'][1][3] = 1.382
    inter['coupling']['scalar'][1][4] = 0.660
    inter['coupling']['scalar'][1][5] = 1.384
    inter['coupling']['scalar'][2][3] = 7.543
    inter['coupling']['scalar'][2][4] = 1.387
    inter['coupling']['scalar'][2][5] = 0.660
    inter['coupling']['scalar'][3][4] = 7.543
    inter['coupling']['scalar'][3][5] = 1.382
    inter['coupling']['scalar'][4][5] = 7.543
    inter['coupling']['scalar'][6][6] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 400
    parameters['npoints'] = 8162
    parameters['zerofill'] = 16586
    parameters['offset'] = 0
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0
    parameters['flip_angle'] = np.pi / 2
    parameters['detection'] = 'uniaxial'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, zerofield, parameters, 'labframe')

    # Apodisation
    fid = apodisation(spin_system, fid - np.mean(fid), [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    zero_field_benzene()
