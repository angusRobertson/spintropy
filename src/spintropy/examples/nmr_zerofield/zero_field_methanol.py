"""
Zero-field NMR spectroscopy - 13C methanol. Set to reproduce
Figure 1 from http://dx.doi.org/10.1016/j.cplett.2013.06.042

Translated from zero_field_methanol.m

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


@add_citation('Theis2013', 'Zero-field NMR J-coupling multiplets')
def zero_field_methanol():
    """Zero-field NMR spectroscopy of 13C methanol."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H', '1H', '13C']

    # Interactions
    sys['magnet'] = 0
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0, 0, 0]}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][3] = 141.0
    inter['coupling']['scalar'][1][3] = 141.0
    inter['coupling']['scalar'][2][3] = 141.0
    inter['coupling']['scalar'][3][3] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_group'] = ['S3']
    bas['sym_spins'] = [[0, 1, 2]]

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 700
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16384
    parameters['offset'] = 0
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0
    parameters['flip_angle'] = np.pi / 2
    parameters['detection'] = 'uniaxial'

    # Enable zero track elimination
    sys['enable'] = ['zte']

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
    zero_field_methanol()
