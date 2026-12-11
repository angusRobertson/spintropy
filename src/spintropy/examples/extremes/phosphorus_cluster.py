"""
Phosphorus system simulation for Gerhard Hagele. Done by brute
force Liouville space time propagation.

WARNING: needs 32 CPU cores, 128 GB of RAM and
         a Titan V or later.

Run time on the above: hours

Translated from phosphorus_cluster.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def phosphorus_cluster():
    """31P NMR spectrum of a phosphorus cluster by brute force."""

    # Magnet induction
    sys = {}
    sys['magnet'] = 7.04

    # Isotopes
    sys['isotopes'] = ['31P'] * 7 + ['1H'] * 9 + ['1H'] * 9 + ['1H'] * 9

    # Chemical shifts
    n_spins = 34
    inter = {}
    inter['zeeman'] = {'scalar': [None] * n_spins}
    inter['zeeman']['scalar'][0] = -99.6
    inter['zeeman']['scalar'][1] = -0.33
    inter['zeeman']['scalar'][2] = -0.33
    inter['zeeman']['scalar'][3] = -0.33
    inter['zeeman']['scalar'][4] = -156.7
    inter['zeeman']['scalar'][5] = -156.7
    inter['zeeman']['scalar'][6] = -156.7
    for n in range(7, 34):
        inter['zeeman']['scalar'][n] = 0.21

    # J-couplings
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    inter['coupling']['scalar'][0][1] = -323.22
    inter['coupling']['scalar'][0][2] = -323.22
    inter['coupling']['scalar'][0][3] = -323.22
    inter['coupling']['scalar'][0][4] = 46.18
    inter['coupling']['scalar'][0][5] = 46.18
    inter['coupling']['scalar'][0][6] = 46.18
    inter['coupling']['scalar'][1][4] = -354.82
    inter['coupling']['scalar'][2][5] = -354.82
    inter['coupling']['scalar'][3][6] = -354.82
    inter['coupling']['scalar'][1][5] = 25.79
    inter['coupling']['scalar'][2][6] = 25.79
    inter['coupling']['scalar'][3][4] = 25.79
    inter['coupling']['scalar'][1][6] = -9.04
    inter['coupling']['scalar'][2][4] = -9.04
    inter['coupling']['scalar'][3][5] = -9.04
    inter['coupling']['scalar'][1][2] = -16.63
    inter['coupling']['scalar'][2][3] = -16.63
    inter['coupling']['scalar'][3][1] = -16.63
    inter['coupling']['scalar'][4][5] = -214.10
    inter['coupling']['scalar'][5][6] = -214.10
    inter['coupling']['scalar'][6][4] = -214.10

    # Proton couplings to the 31P at index 1
    for n in range(7, 16):
        inter['coupling']['scalar'][1][n] = 4.0

    # Proton couplings to the 31P at index 2
    for n in range(16, 25):
        inter['coupling']['scalar'][2][n] = 4.0

    # Proton couplings to the 31P at index 3
    for n in range(25, 34):
        inter['coupling']['scalar'][3][n] = 4.0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1
    bas['longitudinal'] = [['1H']]
    bas['projections'] = [1]

    # Symmetry
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [[7, 8, 9], [16, 17, 18], [25, 26, 27]]

    # Greedy parallelisation ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['31P']
    parameters['rho0'] = state(spin_system, 'L+', '31P')
    parameters['coil'] = state(spin_system, 'L+', '31P')
    parameters['decouple'] = []
    parameters['offset'] = -10000
    parameters['sweep'] = 30000
    parameters['npoints'] = 16536
    parameters['zerofill'] = 65536
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = np.real(fftshift(fft(fid, parameters['zerofill'])))

    # Plotting
    kfigure()
    plot_1d(spin_system, spectrum, parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    phosphorus_cluster()
