"""
ALTADENA experiment simulation for the parahydrogenation of acrolein
into propanal. Simple model of the ALTADENA effect is used: perfect-
ly adiabatic transfer is assumed and the isotropic mixing in low fi-
eld is ignored completely. Note the small flip angle.

Translated from altadena_propanal.m

Calculation time: seconds

MATLAB implementation author(s):

    hui@ufl.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, hp_acquire, kfigure, liquid, operator, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def altadena_propanal():
    """ALTADENA experiment for the parahydrogenation of acrolein into propanal."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H']

    # Magnetic field
    sys['magnet'] = 7.05

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.11, 1.11, 1.11, 2.46, 2.46, 9.79]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][0][3] = 7.3
    inter['coupling']['scalar'][1][3] = 7.3
    inter['coupling']['scalar'][2][3] = 7.3
    inter['coupling']['scalar'][0][4] = 7.3
    inter['coupling']['scalar'][1][4] = 7.3
    inter['coupling']['scalar'][2][4] = 7.3
    inter['coupling']['scalar'][3][5] = 1.4
    inter['coupling']['scalar'][4][5] = 1.4

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_group'] = ['S3', 'S2']
    bas['sym_spins'] = [[0, 1, 2], [3, 4]]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = (
        state(spin_system, ['Lz', 'Lz'], [0, 3])
        - 0.5 * state(spin_system, ['Lz'], [0])
        + 0.5 * state(spin_system, ['Lz'], [3])
    )
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['pulse_op'] = operator(spin_system, 'Ly', '1H')
    parameters['pulse_angle'] = np.pi / 100
    parameters['decouple'] = []
    parameters['offset'] = 500
    parameters['sweep'] = 1000
    parameters['npoints'] = 1024
    parameters['zerofill'] = 8192
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    altadena_propanal()
