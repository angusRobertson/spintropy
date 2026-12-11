"""
1D PRESS example. Three independent spin systems are localised
in three areas of a 1D sample. The areas are selectively excited
and their NMR spectra recorded. The following are the frequencies
to excite the three substances:

  pulse_frq=+100e3  - substances B and C

  pulse_frq=0       - substance C

  pulse_frq=-100e3  - substances A and C

Simulation time: seconds, faster with a GPU.

Translated from press_1d_example.m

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
    kgrid,
    ktitle,
    kxlabel,
    plot_1d,
    press_1d,
    press_voxel_1d,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)


def press_1d_example():
    """1D PRESS voxel selection and spectroscopy."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 3.0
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

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 500000
    parameters['npoints'] = 128
    parameters['axis_units'] = 'kHz'
    parameters['invert_axis'] = 1
    parameters['ss_grad_amp'] = 30e-3
    parameters['ro_grad_amp'] = 30e-3

    # Pulse parameters
    parameters['rf_phi'] = np.pi / 2
    # Change this frequency to scan through the sample
    parameters['rf_frq_list'] = -100e3
    parameters['rf_amp_list'] = 2 * np.pi * 5000
    parameters['rf_dur_list'] = 0.5e-4
    parameters['max_rank'] = 3

    # Sample geometry
    parameters['dims'] = 0.30
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 3]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [
        np.concatenate([np.zeros((10, 1)), np.ones((30, 1)), np.zeros((60, 1))]),
        np.concatenate([np.zeros((60, 1)), np.ones((30, 1)), np.zeros((10, 1))]),
        np.concatenate([np.ones((60, 1)), np.ones((30, 1)), np.ones((10, 1))]),
    ]
    parameters['rho0_st'] = [
        state(spin_system, ['Lz'], [0]) + state(spin_system, ['Lz'], [1]),
        state(spin_system, ['Lz'], [2]) + state(spin_system, ['Lz'], [3]),
        state(spin_system, ['Lz'], [4]) + state(spin_system, ['Lz'], [5]),
    ]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', 'all')]

    # Show the phantom
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 3, 1)
    sample_phantom = parameters['rho0_ph'][0] + parameters['rho0_ph'][1] + parameters['rho0_ph'][2]
    plt.plot(np.arange(1, sample_phantom.shape[0] + 1), sample_phantom)
    plt.ylim([0, 3])
    ktitle('sample phantom')
    kgrid()
    kxlabel('pixels')
    plt.draw()

    # Run voxel selection diagnostics
    phan = imaging(spin_system, press_voxel_1d, parameters)

    # Plotting
    plt.subplot(1, 3, 2)
    excitation_profile = np.real(phan)
    plt.plot(np.arange(1, excitation_profile.shape[0] + 1), excitation_profile)
    kgrid()
    ktitle('excitation profile')
    kxlabel('pixels')
    plt.draw()

    # Run PRESS 1D
    parameters['sweep'] = 1000
    parameters['axis_units'] = 'ppm'
    fid = imaging(spin_system, press_1d, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos']])

    # Magnitude Fourier transform
    spec = np.abs(fftshift(fft(ifftshift(fid))))

    # Plotting
    plt.subplot(1, 3, 3)
    plot_1d(spin_system, spec, parameters)
    ktitle('voxel spectrum')
    plt.show()

    spinach_capture(phan=phan, spec=spec)


if __name__ == '__main__':
    press_1d_example()
