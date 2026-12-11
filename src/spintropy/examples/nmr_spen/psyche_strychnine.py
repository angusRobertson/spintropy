"""
PSYCHE pure-shift NMR spectrum of strychnine.

Translated from psyche_strychnine.m

Calculation time: hours, faster on a GPU.

MATLAB implementation author(s):

    mohammadali.foroozandeh@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fft2, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    imaging,
    kfigure,
    plot_1d,
    plot_2d,
    psyche,
    scale_figure,
    spinach_capture,
    state,
    strychnine,
)


def psyche_strychnine():
    """PSYCHE pure-shift NMR spectrum of strychnine."""

    # Strychnine spin system
    sys, inter = strychnine(['1H'])

    # Move shifts into spectral window
    inter['zeeman']['scalar'] = [v - 5.0 for v in inter['zeeman']['scalar']]

    # Magnetic induction
    sys['magnet'] = 11.7

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['connectivity'] = 'scalar_couplings'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1

    # Algorithmic options ('gpu' may be added to the list)
    sys['tols'] = {'inter_cutoff': 2.0}
    sys['disable'] = ['pt', 'colorbar']
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, sweep in Hz, gradient amplitude in T/m
    parameters = {}
    parameters['offset'] = 0
    parameters['sweep'] = [100, 5000]
    parameters['npoints'] = [32, 2048]
    parameters['zerofill'] = [128, 8192]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'
    parameters['g_amp'] = 0.015

    # Saltire chirp parameters: flip angle (degrees), pulse width (s),
    # sweep width (Hz), number of points and smoothing factor
    parameters['beta'] = 20
    parameters['duration'] = 0.015
    parameters['bandwidth'] = 10000
    parameters['pulsenpoints'] = 1000
    parameters['smfactor'] = 20
    parameters['chirptype'] = 'smoothed'

    # Coherent evolution timesteps
    parameters['timestep1'] = 1 / parameters['sweep'][0]
    parameters['timestep2'] = 1 / parameters['sweep'][1]
    parameters['delta'] = parameters['timestep1'] / 4

    # Sample parameters, length in m
    parameters['dims'] = 0.015
    parameters['npts'] = 1000
    parameters['deriv'] = ['period', 7]

    # Diffusion (m^2/s) and flow
    parameters['diff'] = 0
    parameters['u'] = np.zeros((parameters['npts'], 1))

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Relaxation phantom
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Simulation
    fid = imaging(spin_system, psyche, parameters)

    # Reconstructing the pure shift FID
    np_chunk = int(parameters['sweep'][1] / parameters['sweep'][0])
    fidps = fid[:np_chunk, :].flatten(order='F')

    # Apodisation
    fidps = apodisation(spin_system, fidps, [['gauss', 6]])

    # Fourier transform
    spectrum_2d = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))
    spectrum_ps = fftshift(fft(fidps, parameters['zerofill'][1]))

    # Plotting: full 2D version
    kfigure()
    scale_figure(np.array([2.0, 1.5]))
    plt.subplot(1, 2, 1)
    plot_2d(spin_system, np.abs(spectrum_2d), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'positive')

    # Plotting: 1D projection
    plt.subplot(1, 2, 2)
    params_1d = dict(parameters)
    params_1d['sweep'] = parameters['sweep'][1]
    params_1d['zerofill'] = parameters['zerofill'][1]
    plot_1d(spin_system, np.imag(spectrum_ps), params_1d)
    plt.show()

    spinach_capture(spectrum_2d=spectrum_2d, spectrum_ps=spectrum_ps)


if __name__ == '__main__':
    psyche_strychnine()
