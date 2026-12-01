"""
Zero-field NMR spectroscopy - 15N pyridine. Set to reproduce
Fig 2 from http://dx.doi.org/10.1103/PhysRevLett.107.107601

Translated from small_field_formic_acid.m

Calculation time: seconds

MATLAB implementation author(s):

    ortmeier@ncsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, zerofield

import matplotlib.pyplot as plt


@add_citation('Ledbetter2011', 'Near-zero-field NMR experiment')
def small_field_formic_acid():
    """Small-field NMR spectroscopy of formic acid."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 1.76e-7

    # Spin system
    sys['isotopes'] = ['1H', '13C']

    # Interactions
    inter = {}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 221

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 600
    parameters['npoints'] = 8196
    parameters['zerofill'] = 16384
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
    small_field_formic_acid()
