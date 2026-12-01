"""
Small-field NMR spectroscopy - acetonitrile with 13C on the
methyl group. Set to reproduce Figure 3 from

      http://dx.doi.org/10.1103/PhysRevLett.107.107601

Translated from small_field_acetonitrile.m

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


@add_citation('Ledbetter2011', 'Near-zero-field NMR experiment')
def small_field_acetonitrile():
    """Small-field NMR spectroscopy of acetonitrile."""

    # Magnetic field, 2.64 mG
    sys = {}
    sys['magnet'] = 2.64e-3 * 1e-4

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '13C']

    # Interactions
    inter = {}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][3] = 136.200
    inter['coupling']['scalar'][1][3] = 136.200
    inter['coupling']['scalar'][2][3] = 136.200

    # Temperature
    inter['temperature'] = 298

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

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
    small_field_acetonitrile()
