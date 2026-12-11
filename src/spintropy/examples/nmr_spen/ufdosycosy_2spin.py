"""
Ultrafast 3D DOSY-COSY for a two-spin system.

Translated from ufdosycosy_2spin.m

Calculation time: hours on NVidia Tesla A100, much longer on CPU

MATLAB implementation author(s):

    Ludmilla Guduff
    Jean-Nicolas Dumez

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import assume, basis, create, imaging, kfigure, spendosycosy, spinach_capture, state, volplot


def ufdosycosy_2spin():
    """Ultrafast 3D DOSY-COSY for a two-spin system."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H']

    # Interactions
    sys['magnet'] = 14.1
    inter = {}
    inter['zeeman'] = {'scalar': [2.0, -1.3]}
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 15
    inter['coupling']['scalar'][1][1] = 0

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

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Sample geometry, length in m
    parameters = {}
    parameters['dims'] = 0.015
    parameters['npts'] = 3000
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
    parameters['diff'] = 4e-10

    # Acquisition parameters, times in s, sweep and offset in Hz, gradient amplitude in T/m
    parameters['spins'] = ['1H']
    parameters['td'] = 0.100
    parameters['deltat'] = 1.5e-6
    parameters['sweep'] = 1302
    parameters['npoints1'] = 128
    parameters['npoints2'] = 64
    parameters['nloops'] = 256
    parameters['Ga'] = 0.52
    parameters['offset'] = 600

    # Encoding parameters, durations in s, bandwidth in Hz, gradient in T/m
    parameters['pulsenpoints'] = 1000
    parameters['smfactor'] = 0.1
    parameters['Te'] = 0.0015
    parameters['Tau'] = 0.0016
    parameters['BW'] = 110000
    parameters['Ge'] = 0.2535
    parameters['chirptype'] = 'smoothed'

    # Equation for the fit: diffusion coefficient scale and FOV limits
    parameters['dscale'] = 1e-10
    parameters['fovmin'] = -0.0041
    parameters['fovmax'] = +0.0041

    # Window multiplication and apodization
    parameters['apodize'] = 'hamming'
    parameters['window'] = 'sine'

    # Fitting model
    parameters['model'] = 'keeler_corr'

    # Simulation
    fid = imaging(spin_system, spendosycosy, parameters)

    # Processing
    spectrum = fftshift(fft(fid, axis=0), axes=0)
    spectrum = fftshift(fft(spectrum, axis=1), axes=1)
    spectrum = fftshift(fft(spectrum, axis=2), axes=2)

    # Plotting
    kfigure()
    volplot(np.abs(spectrum) ** 0.5, [-1, 1, -1, 1, -1, 1])
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ufdosycosy_2spin()
