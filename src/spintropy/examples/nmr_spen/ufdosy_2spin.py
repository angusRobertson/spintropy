"""
Ultrafast DOSY for two coupled spins with additional complications
like DD and CSA relaxation, and spatial flow.

Calculation time: minutes on NVidia Tesla A100, much longer on CPU

Ludmilla Guduff
Jean-Nicolas Dumez

Translated from ufdosy_2spin.m

MATLAB implementation author(s):

    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    imaging,
    kfigure,
    kxlabel,
    kylabel,
    relaxation,
    spendosy,
    spin,
    spinach_capture,
    state,
)


def ufdosy_2spin():
    """Ultrafast DOSY for two coupled spins with relaxation and flow."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H']

    # Interactions
    sys['magnet'] = 14.1
    inter = {}
    inter['zeeman'] = {'scalar': [6.5, 7.5]}
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 15
    inter['coupling']['scalar'][1][1] = 0

    # CSA tensors
    inter['zeeman']['eigs'] = [[-10, -10, 20], [-10, -10, 20]]
    inter['zeeman']['euler'] = [[0, 0, 0], [0, np.pi / 2, 0]]

    # Coordinates for dipolar relaxation
    inter['coordinates'] = [[0, 0, 0], [0, 0, 2.5]]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['tau_c'] = [1.0e-9]
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'zero'

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt']
    sys['enable'] = ['greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Sample geometry, length in m
    parameters = {}
    parameters['dims'] = 0.015
    parameters['npts'] = 3000
    parameters['deriv'] = ['period', 7]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion (m^2/s) and flow
    parameters['u'] = 1e-4 * np.ones((parameters['npts'], 1))
    parameters['diff'] = 8e-10

    # Acquisition parameters, times in s, gradient amplitude in T/m, offset in Hz
    parameters['spins'] = ['1H']
    parameters['td'] = 0.100
    parameters['deltat'] = 1.5e-6
    parameters['npoints'] = 128
    parameters['nloops'] = 256
    parameters['Ga'] = 0.52
    parameters['offset'] = 3600

    # Encoding parameters, durations in s, bandwidth in Hz, gradient in T/m
    parameters['pulsenpoints'] = 1000
    parameters['smfactor'] = 0.1
    parameters['Te'] = 0.0015
    parameters['Tau'] = 0.0016
    parameters['BW'] = 110000
    parameters['Ge'] = 0.2535
    parameters['chirptype'] = 'smoothed'

    # Simulation
    fid = imaging(spin_system, spendosy, parameters)

    # Processing
    squarespectrum = fftshift(fft(fid, axis=0), axes=0)
    squarespectrum = fftshift(fft(squarespectrum, axis=1), axes=1)

    # Plotting
    npoints2 = squarespectrum.shape[1]
    gamma = spin(parameters['spins'][0])[1]
    magnet_mhz = 1e-6 * sys['magnet'] * gamma / (2 * np.pi)
    sw_conv = 1 / (2 * parameters['npoints'] * parameters['deltat']) / magnet_mhz
    ppm_axis = np.arange(-npoints2 / 2, npoints2 / 2) / npoints2 * sw_conv + parameters['offset'] / magnet_mhz
    fov = (1 / parameters['deltat']) * 2 * np.pi / (gamma * parameters['Ga'])
    npts_disp = squarespectrum.shape[0]
    disp_axis = fov * np.arange(-npts_disp / 2, npts_disp / 2) / npts_disp

    kfigure()
    plt.imshow(
        np.abs(squarespectrum),
        aspect='auto',
        extent=[ppm_axis[0], ppm_axis[-1], 1000 * disp_axis[-1], 1000 * disp_axis[0]],
    )
    kxlabel('chemical shift / ppm')
    kylabel('FOV / mm')
    plt.show()

    spinach_capture(squarespectrum=squarespectrum)


if __name__ == '__main__':
    ufdosy_2spin()
