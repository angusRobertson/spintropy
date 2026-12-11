"""
PASADENA experiment simulation for the parahydrogenation of styrene
into ethylbenzene. Set to reproduce the top trace of Fig 5 in

               https://doi.org/10.1039/b914188j

Translated from pasadena_ethylbenzene.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    hp_acquire,
    kfigure,
    liquid,
    operator,
    plot_1d,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Korchak2009', 'PASADENA polarisation in multi-spin systems')
def pasadena_ethylbenzene():
    """PASADENA experiment for the parahydrogenation of styrene into ethylbenzene."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H']

    # Magnetic field
    sys['magnet'] = 7.05

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.201, 1.201, 1.201, 2.625, 2.625, 7.207, 7.207, 7.265, 7.265, 7.155]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 10 for _ in range(10)]}
    inter['coupling']['scalar'][0][3] = 7.63
    inter['coupling']['scalar'][1][3] = 7.63
    inter['coupling']['scalar'][2][3] = 7.63
    inter['coupling']['scalar'][0][4] = 7.63
    inter['coupling']['scalar'][1][4] = 7.63
    inter['coupling']['scalar'][2][4] = 7.63
    inter['coupling']['scalar'][5][7] = 7.63
    inter['coupling']['scalar'][5][9] = 1.26
    inter['coupling']['scalar'][6][8] = 7.63
    inter['coupling']['scalar'][6][9] = 1.26
    inter['coupling']['scalar'][7][9] = 7.44
    inter['coupling']['scalar'][8][9] = 7.44

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1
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
    parameters['rho0'] = state(spin_system, ['Lz', 'Lz'], [0, 3])
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['pulse_op'] = operator(spin_system, 'Ly', '1H')
    parameters['pulse_angle'] = -np.pi / 4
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
    fid = apodisation(spin_system, fid, [['gauss', 10]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pasadena_ethylbenzene()
