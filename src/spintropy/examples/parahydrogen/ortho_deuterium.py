"""
Ortho-deuteration simulation for acrylonitrile in Figure 1 of
the paper by Natterer, Greve, and Bargon:

        https://doi.org/10.1016/S0009-2614(98)00784-2

Simulation time: seconds

Translated from ortho_deuterium.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    anakin.aden@mpinat.mpg.de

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
    deut_pair,
    hp_acquire,
    kfigure,
    liquid,
    operator,
    plot_1d,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Natterer1998', 'Orthodeuterium induced polarization')
def ortho_deuterium():
    """Ortho-deuteration simulation for acrylonitrile."""

    # Bargon's magnet
    sys = {}
    sys['magnet'] = 4.697

    # Deuteration product
    sys['isotopes'] = ['1H', '1H', '2H', '1H', '2H']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.2, 1.2, 1.2, 2.3, 2.3]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 5 for _ in range(5)]}
    inter['coupling']['scalar'][0][2] = 2.0
    inter['coupling']['scalar'][1][2] = 2.0
    inter['coupling']['scalar'][3][4] = 2.0
    inter['coupling']['scalar'][2][3] = 1.2
    inter['coupling']['scalar'][0][4] = 1.2
    inter['coupling']['scalar'][1][4] = 1.2
    inter['coupling']['scalar'][2][4] = 0.2

    # Hilbert space
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Continuous deuteration
    options = {'dephasing': 1}

    # Singlet and quintet on deuterium
    S, _, Q, _, _ = deut_pair(spin_system, 2, 4, options)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['2H']
    parameters['rho0'] = S + Q[0] + Q[1] + Q[2] + Q[3] + Q[4]
    parameters['coil'] = state(spin_system, 'L+', '2H')
    parameters['pulse_op'] = operator(spin_system, 'Ly', '2H')
    parameters['pulse_angle'] = np.pi / 4
    parameters['decouple'] = []
    parameters['offset'] = 50
    parameters['sweep'] = 120
    parameters['npoints'] = 1024
    parameters['zerofill'] = 4096
    parameters['axis_units'] = 'ppm'

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation and sign flip
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ortho_deuterium()
