"""
NMR spectrum of 3-phenylmethylene-1H,3H-naphtho-[1,8-c,d]-pyran-1-one,
magnetic parameters from:

             http://dx.doi.org/10.1016/j.saa.2010.11.015

Translated from pa_naphtopyranone.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Penchev2011', 'Naphthopyranone NMR shift and coupling data')
def pa_naphtopyranone():
    """NMR spectrum of 3-phenylmethylene-1H,3H-naphtho-[1,8-c,d]-pyran-1-one."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 14.095

    # Spin system
    sys['isotopes'] = ['1H'] * 12

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [8.345, 7.741, 8.097, 8.354, 7.784, 8.330, 7.059, 7.941, 7.466, 7.326, 7.466, 7.941]}

    # Scalar couplings
    n = 12
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 7.8
    inter['coupling']['scalar'][0][2] = 0.9
    inter['coupling']['scalar'][1][2] = 7.8
    inter['coupling']['scalar'][3][4] = 8.4
    inter['coupling']['scalar'][3][5] = 1.2
    inter['coupling']['scalar'][4][5] = 7.2
    inter['coupling']['scalar'][7][8] = 7.8
    inter['coupling']['scalar'][7][9] = 1.2
    inter['coupling']['scalar'][8][9] = 7.8
    inter['coupling']['scalar'][9][10] = 7.8
    inter['coupling']['scalar'][9][11] = 1.2
    inter['coupling']['scalar'][10][11] = 7.8

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 4600
    parameters['sweep'] = 1200
    parameters['npoints'] = 4096
    parameters['zerofill'] = 32768
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 10]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pa_naphtopyranone()
