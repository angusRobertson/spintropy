"""
Multiple-quantum (MQ) NMR experiment for a coupled system
of six spins.

Translated from mqs_six_spin.m

Calculation time: minutes

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    jean-nicolas.dumez@univ-nantes.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import (
    apodisation,
    basis,
    create,
    kfigure,
    kxlabel,
    kylabel,
    liquid,
    mqs_refocus,
    plot_2d,
    scale_figure,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def mqs_six_spin():
    """Multiple-quantum (MQ) NMR experiment for a coupled system of six spins."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 14.1

    # Chemical shifts
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [-1.0, -0.5, 0.0, +0.3, +0.7, +1.1]}

    # J couplings
    n = 6
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    # 3J couplings
    inter['coupling']['scalar'][0][1] = 8.77
    inter['coupling']['scalar'][1][2] = 7.40
    inter['coupling']['scalar'][2][3] = 7.40
    inter['coupling']['scalar'][3][4] = 8.77
    inter['coupling']['scalar'][4][5] = 8.77
    # 4J couplings
    inter['coupling']['scalar'][0][2] = 2.60
    inter['coupling']['scalar'][1][3] = 2.60
    inter['coupling']['scalar'][2][4] = 2.60
    inter['coupling']['scalar'][0][5] = 2.60
    # 5J couplings
    inter['coupling']['scalar'][0][3] = 2.00
    inter['coupling']['scalar'][1][4] = 2.00
    inter['coupling']['scalar'][1][5] = 2.00
    inter['coupling']['scalar'][3][5] = 2.00
    # 6J couplings
    inter['coupling']['scalar'][0][4] = 2.00
    inter['coupling']['scalar'][2][5] = 2.00
    inter['coupling']['scalar'][5][5] = 0

    # Coherence to select
    parameters = {}
    parameters['mqorder'] = [+6, -1]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial and detection states
    parameters['rho0'] = state(spin_system, 'Lz', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')

    # Sequence parameters, offset and sweep in Hz
    parameters['angle'] = np.pi / 2
    parameters['offset'] = [0, 0]
    parameters['sweep'] = [2400, 2400]
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H', '1H']
    parameters['axis_units'] = 'ppm'

    # Tau delays, seconds
    parameters['delay_1'] = 0.1
    parameters['delay_2'] = 0.1

    # Run simulation
    fid = liquid(spin_system, mqs_refocus, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum_conv = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum_conv), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'both')
    kxlabel('1Q / ppm')
    kylabel('6Q / ppm')
    plt.show()

    spinach_capture(spectrum_conv=spectrum_conv)


if __name__ == '__main__':
    mqs_six_spin()
