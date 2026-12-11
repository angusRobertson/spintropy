"""
6Q ultrafast MaxQ NMR spectrum for a coupled six-spin
system in the presence of realistic diffusion.

Translated from ufmq_6spin.m

Calculation time: hours on NVidia Tesla A100, much longer on CPU

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il
    jean-nicolas.dumez@univ-nantes.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import basis, create, imaging, kfigure, plot_uf, spin, spinach_capture, state, ufmq


def ufmq_6spin():
    """6Q ultrafast MaxQ NMR for a coupled six-spin system."""

    # Magnetic field, Tesla
    sys = {}
    sys['magnet'] = 14.1

    # Chemical shifts
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [-1.0, -0.5, 0.0, +0.3, +0.7, +0.9]}

    # 3J couplings
    n = 6
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 8.00
    inter['coupling']['scalar'][1][2] = 8.00
    inter['coupling']['scalar'][2][3] = 8.00
    inter['coupling']['scalar'][3][4] = 8.00

    # 4J couplings
    inter['coupling']['scalar'][0][2] = 4.00
    inter['coupling']['scalar'][0][3] = 4.00
    inter['coupling']['scalar'][1][3] = 4.00
    inter['coupling']['scalar'][2][4] = 4.00
    inter['coupling']['scalar'][0][5] = 4.00
    inter['coupling']['scalar'][4][5] = 4.00

    # 5J couplings
    inter['coupling']['scalar'][1][4] = 4.00
    inter['coupling']['scalar'][1][5] = 4.00
    inter['coupling']['scalar'][3][5] = 4.00

    # 6J couplings
    inter['coupling']['scalar'][0][4] = 2.00
    inter['coupling']['scalar'][2][5] = 2.00
    inter['coupling']['scalar'][5][5] = 0

    # Coherence selection
    parameters = {}
    parameters['mqorder'] = +6

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt']
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry, length in m
    parameters['dims'] = 0.015
    parameters['npts'] = 300
    parameters['deriv'] = ['period', 7]

    # Relaxation phantom
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion (m^2/s) and flow
    parameters['u'] = np.zeros((parameters['npts'], 1))
    parameters['diff'] = 18e-10

    # Acquisition parameters, time step in s
    parameters['spins'] = ['1H']
    parameters['offset'] = 0
    parameters['deltat'] = 6e-06
    parameters['npoints'] = 120
    parameters['nloops'] = 50

    # Calculate maximal k-value
    k_max = parameters['npoints'] / parameters['dims']

    # Get acquisition gradient duration, s
    Ta = parameters['deltat'] * parameters['npoints']

    # Get acquisition gradient amplitude, T/m
    gamma = spin(parameters['spins'][0])[1]
    parameters['Ga'] = ((2 * np.pi) * k_max) / (gamma * Ta)

    # Timings, s
    parameters['delay'] = 0.041

    # Encoding parameters, duration in s, bandwidth in Hz, gradient in T/m
    parameters['pulsenpoints'] = 500
    parameters['nWURST'] = 40
    parameters['Te'] = 0.015
    parameters['BW'] = 15000
    parameters['Ge'] = 0.023
    parameters['chirptype'] = 'wurst'

    # Simulation
    ktdata = imaging(spin_system, ufmq, parameters)

    # Plot echoes, one pixel per data point, centred on its 1-based row and column number
    # DIV: 677bada00ca20626de839a
    kfigure(2)
    plt.subplot(1, 2, 1)
    n_k_points, n_t2_points = ktdata.shape
    plt.imshow(np.real(ktdata), aspect='auto', extent=(0.5, n_t2_points + 0.5, n_k_points + 0.5, 0.5))
    plt.xlabel(r'$t_2$ dimension points')
    plt.ylabel('k-space points')

    # Fourier transform in the conventional dimension
    kwdata_sim = fftshift(fft(ktdata, axis=1), axes=1)

    # Plot the spectrum
    plt.subplot(1, 2, 2)
    parameters['axis_units'] = 'ppm'
    parameters['offset_uf_cov'] = 0
    parameters['spins'] = ['1H', '1H']
    parameters['offset'] = [0, 0]
    plot_uf(spin_system, np.abs(kwdata_sim), parameters)

    plt.show()

    spinach_capture(ktdata=ktdata, kwdata_sim=kwdata_sim)


if __name__ == '__main__':
    ufmq_6spin()
