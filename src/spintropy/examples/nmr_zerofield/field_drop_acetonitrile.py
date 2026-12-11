"""
Zero-field NMR spectroscopy - acetonitrile. The simulation
proceeds by computing the exact thermal equilibrium state
and then propagating it through a time-dependent field drop.
Set to reproduce Figure 7 from

         https://doi.org/10.1016/j.jmr.2017.08.016

Translated from field_drop_acetonitrile.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, zulf_abrupt

import matplotlib.pyplot as plt


@add_citation('Wilzewski2017', 'Zero- to ultralow-field NMR couplings')
def field_drop_acetonitrile():
    """Zero-field NMR via field drop for acetonitrile."""

    # Magnetic field (polariser)
    sys = {}
    sys['magnet'] = 2.0

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '13C', '13C', '15N']

    # Interactions
    inter = {}
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][0][3] = 136.200
    inter['coupling']['scalar'][1][3] = 136.200
    inter['coupling']['scalar'][2][3] = 136.200
    inter['coupling']['scalar'][0][4] = -9.924
    inter['coupling']['scalar'][1][4] = -9.924
    inter['coupling']['scalar'][2][4] = -9.924
    inter['coupling']['scalar'][0][5] = -1.688
    inter['coupling']['scalar'][1][5] = -1.688
    inter['coupling']['scalar'][2][5] = -1.688
    inter['coupling']['scalar'][3][4] = 57.010
    inter['coupling']['scalar'][3][5] = 2.822
    inter['coupling']['scalar'][4][5] = -17.419
    inter['coupling']['scalar'][5][5] = 0

    # Temperature
    inter['temperature'] = 298

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_group'] = ['S3']
    bas['sym_spins'] = [[0, 1, 2]]

    # Sequence parameters, drop field in Tesla, drop rate in Hz, drop time in seconds
    parameters = {}
    parameters['sweep'] = 700
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16586
    parameters['offset'] = 0
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0
    parameters['drop_field'] = 0.1e-3
    parameters['drop_rate'] = 10
    parameters['drop_time'] = 0.5
    parameters['drop_npoints'] = 100
    parameters['flip_angle'] = np.pi / 2
    parameters['detection'] = 'uniaxial'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, zulf_abrupt, parameters, 'labframe')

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
    field_drop_acetonitrile()
