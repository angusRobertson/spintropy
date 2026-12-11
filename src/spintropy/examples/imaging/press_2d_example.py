"""
2D PRESS example. Three independent spin systems are localised
in three spots of a 2D sample. The spots are selectively excited
and their NMR spectra recorded. The following are the frequencies
to excite the three substances:

   parameters['rf_frq_list'] = [-120e3, -100e3]  - substance A

   parameters['rf_frq_list'] = [-80e3, -10e3]    - substance B

   parameters['rf_frq_list'] = [+30e3, +100e3]   - substance C

Simulation time: minutes, faster with a GPU.

Translated from press_2d_example.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift, ifftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    imaging,
    kfigure,
    ktitle,
    mri_2d_plot,
    plot_1d,
    press_2d,
    press_voxel_2d,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)


def press_2d_example():
    """2D PRESS voxel selection and spectroscopy."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 3.0

    # Spin systems
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [-3, 3, -2, 2, -1, 1]}

    # J-couplings
    n = 6
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][2][3] = 20
    inter['coupling']['scalar'][4][5] = 30

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Disable path tracing
    sys['disable'] = ['pt']

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, gradient amplitudes in T/m
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 1000
    parameters['axis_units'] = 'ppm'
    parameters['npoints'] = 128
    parameters['invert_axis'] = 1
    parameters['ss_grad_amp'] = [25e-3, 25e-3]
    parameters['image_size'] = [101, 105]
    parameters['sp_grad_amp'] = 5e-3
    parameters['sp_grad_dur'] = 5e-4

    # Pulse parameters (lists for 2D)
    parameters['rf_phi'] = [np.pi / 2, np.pi / 2]
    # Change these frequencies to scan through the sample
    parameters['rf_frq_list'] = [-120e3, -100e3]
    parameters['rf_amp_list'] = [2 * np.pi * 5000, 2 * np.pi * 5000]
    parameters['rf_dur_list'] = [0.5e-4, 1.0e-4]
    parameters['max_rank'] = [3, 3]

    # Sample geometry
    parameters['dims'] = [0.30, 0.25]
    parameters['npts'] = [108, 90]
    parameters['deriv'] = ['period', 3]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros(parameters['npts'])]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    X, Y = np.meshgrid(np.arange(1, parameters['npts'][0] + 1), np.arange(1, parameters['npts'][1] + 1), indexing='ij')
    parameters['rho0_ph'] = [
        ((X - 15) ** 2 + (Y - 15) ** 2 < 10**2).astype(float),
        ((X - 30) ** 2 + (Y - 40) ** 2 < 10**2).astype(float),
        ((X - 70) ** 2 + (Y - 80) ** 2 < 10**2).astype(float),
    ]
    parameters['rho0_st'] = [
        state(spin_system, 'Lz', [0, 1]),
        state(spin_system, 'Lz', [2, 3]),
        state(spin_system, 'Lz', [4, 5]),
    ]
    parameters['coil_ph'] = [np.ones(parameters['npts'])]
    parameters['coil_st'] = [state(spin_system, 'L+', 'all')]

    # Show the phantom
    fig = kfigure()
    scale_figure(np.array([2.0, 1.0]))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    plt.sca(ax1)
    mri_2d_plot(parameters['rho0_ph'][0] + parameters['rho0_ph'][1] + parameters['rho0_ph'][2], parameters, 'phantom')
    ktitle('sample phantom')
    plt.draw()

    # Run active volume diagnostics
    phan = imaging(spin_system, press_voxel_2d, parameters)
    plt.sca(ax2)
    mri_2d_plot(phan, parameters, 'phantom')
    ktitle('active volume')
    plt.draw()

    # Run PRESS 2D
    fid = imaging(spin_system, press_2d, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos']])

    # Magnitude Fourier transform
    spec = np.abs(fftshift(fft(ifftshift(fid))))

    # Plotting
    plt.sca(ax3)
    plot_1d(spin_system, spec, parameters)
    ktitle('active volume spectrum')
    plt.show()

    spinach_capture(phan=phan, spec=spec)


if __name__ == '__main__':
    press_2d_example()
