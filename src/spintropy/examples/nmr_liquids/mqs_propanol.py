"""
Multiple-quantum NMR experiment for a propanol
spin system.

Translated from mqs_propanol.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    jean-nicolas.dumez@univ-nantes.fr
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, create, kfigure, liquid, mqs, plot_2d, scale_figure, spinach_capture, state

import matplotlib.pyplot as plt


def mqs_propanol():
    """Multiple-quantum NMR experiment for a propanol spin system."""

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Chemical shifts
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [3.438, 3.438, 1.429, 1.429, 0.775, 0.775, 0.775]}

    # J couplings
    n = 7
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    # 2J couplings
    inter['coupling']['scalar'][0][2] = 7.5
    inter['coupling']['scalar'][0][3] = 7.5
    inter['coupling']['scalar'][1][2] = 7.5
    inter['coupling']['scalar'][1][3] = 7.5
    inter['coupling']['scalar'][2][4] = 7.0
    inter['coupling']['scalar'][2][5] = 7.0
    inter['coupling']['scalar'][2][6] = 7.0
    inter['coupling']['scalar'][3][4] = 7.0
    inter['coupling']['scalar'][3][5] = 7.0
    inter['coupling']['scalar'][3][6] = 7.0
    # 3J couplings
    inter['coupling']['scalar'][0][4] = 0.5
    inter['coupling']['scalar'][0][5] = 0.5
    inter['coupling']['scalar'][0][6] = 0.5
    inter['coupling']['scalar'][1][4] = 0.5
    inter['coupling']['scalar'][1][5] = 0.5
    inter['coupling']['scalar'][1][6] = 0.5
    inter['coupling']['scalar'][6][6] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_group'] = ['S2', 'S2', 'S3']
    bas['sym_spins'] = [[0, 1], [2, 3], [4, 5, 6]]

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial and detection states
    parameters = {}
    parameters['rho0'] = state(spin_system, 'Lz', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')

    # Sequence parameters
    parameters['angle'] = np.pi / 2
    parameters['offset'] = [1200, 1200]
    parameters['sweep'] = [6000, 2700]
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H', '1H']
    parameters['axis_units'] = 'kHz'

    # Tau delays
    tau_max = [0.0333, 0.0710, 0.5000]

    # Coherence to select
    parameters['mqorder'] = +3

    # Get a figure going
    kfigure()
    scale_figure(np.array([2.5, 1.5]))

    # Loop over tau delays
    for n in range(len(tau_max)):
        # tau delay
        parameters['delay'] = tau_max[n]

        # Run simulation
        fid = liquid(spin_system, mqs, parameters, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['sin'], ['sin']])

        # Fourier transform
        spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

        # Get subplots for different tau values
        plt.subplot(1, 3, n + 1)
        plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'both')
        plt.title(rf'$\tau$ = {parameters["delay"]} s')
        plt.draw()

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mqs_propanol()
