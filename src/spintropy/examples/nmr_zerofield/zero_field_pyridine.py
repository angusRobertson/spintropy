"""
Zero-field NMR spectroscopy - 15N pyridine. Set to reproduce
Figure 3 from http://dx.doi.org/10.1021/ja2112405

Translated from zero_field_pyridine.m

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


@add_citation('Theis2012', 'Zero-field NMR of hyperpolarised pyridine')
def zero_field_pyridine():
    """Zero-field NMR spectroscopy of 15N pyridine."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 0

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '15N']

    # Interactions
    inter = {}
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][0][1] = 4.88
    inter['coupling']['scalar'][3][4] = 4.88
    inter['coupling']['scalar'][0][3] = 0.97
    inter['coupling']['scalar'][1][4] = 0.97
    inter['coupling']['scalar'][0][2] = 1.83
    inter['coupling']['scalar'][2][4] = 1.83
    inter['coupling']['scalar'][0][4] = -0.12
    inter['coupling']['scalar'][1][2] = 7.62
    inter['coupling']['scalar'][2][3] = 7.62
    inter['coupling']['scalar'][1][3] = 1.38
    inter['coupling']['scalar'][0][5] = -10.93
    inter['coupling']['scalar'][4][5] = -10.93
    inter['coupling']['scalar'][1][5] = -1.47
    inter['coupling']['scalar'][3][5] = -1.47
    inter['coupling']['scalar'][2][5] = 0.27
    inter['coupling']['scalar'][5][5] = 0.00

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 60
    parameters['npoints'] = 512
    parameters['zerofill'] = 1024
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
    fid = apodisation(spin_system, fid - np.mean(fid), [['exp', 12]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    zero_field_pyridine()
