"""
Ultrafast COSY for a coupled three-spin system.

Translated from ufcosy_3spin.m

Calculation time: minutes on NVidia Tesla A100, much longer on CPU

MATLAB implementation author(s):

    Jean-Nicolas Dumez
    Ludmilla Guduff

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import basis, create, imaging, kfigure, kgrid, spencosy, spinach_capture, state


def ufcosy_3spin():
    """Ultrafast COSY for a coupled three-spin system."""

    # Interactions
    sys = {}
    sys['magnet'] = 14.0
    sys['isotopes'] = ['1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [3.70 - 4.0, 3.92 - 4.0, 4.50 - 4.0]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][2] = 12
    inter['coupling']['scalar'][0][2] = 4
    inter['coupling']['scalar'][2][2] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt']
    sys['enable'] = ['greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry, length in m
    parameters = {}
    parameters['dims'] = 0.015
    parameters['npts'] = 500
    parameters['deriv'] = ['period', 3]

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
    parameters['diff'] = 0

    # Acquisition parameters, time step in s, gradient amplitude in T/m
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0
    parameters['deltat'] = 0.5e-6
    parameters['npoints'] = 512
    parameters['nloops'] = 128
    parameters['Ga'] = 0.50

    # Encoding parameters, duration in s, bandwidth in Hz, gradient in T/m
    parameters['pulsenpoints'] = 1000
    parameters['nWURST'] = 40
    parameters['Te'] = 0.015
    parameters['BW'] = 10e3
    parameters['Ge'] = 0.01

    # Coherence selection parameters, gradient in T/m, duration in s
    parameters['Gp'] = 0.47
    parameters['Tp'] = 0.001

    # Simulation
    fid = imaging(spin_system, spencosy, parameters)

    # Processing and plotting
    spectrum = fftshift(fft(fid, axis=1), axes=1)
    kfigure()

    # The contours at the spectrum's column and row numbers, counted from one
    column_numbers = np.arange(1, spectrum.shape[1] + 1)
    row_numbers = np.arange(1, spectrum.shape[0] + 1)
    plt.contour(column_numbers, row_numbers, np.abs(spectrum))
    kgrid()
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ufcosy_3spin()
