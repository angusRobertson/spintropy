"""
Simple phase-encoded 2D imaging example.

Translated from phase_encoding_2d.m

Calculation time: seconds.

MATLAB implementation author(s):

    Ahmed Allami
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    imaging,
    kfigure,
    ktitle,
    mri_2d_plot,
    phase_enc_2d,
    rlx_t1_t2,
    scale_figure,
    spinach_capture,
    state,
)


def phase_encoding_2d():
    """Simple phase-encoded 2D imaging."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}

    # Relaxation model
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['r1_rates'] = [30.0]
    inter['r2_rates'] = [70.0]

    # Disable path tracing and Krylov
    sys['disable'] = ['pt', 'krylov']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, gradient amplitudes in T/m
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0.0
    parameters['image_size'] = [101, 105]
    parameters['ro_grad_amp'] = 4.3e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters['pe_grad_amp'] = 3.8e-3
    parameters['pe_grad_dur'] = 1e-3
    parameters['t_echo'] = 0.025

    # Sample geometry
    parameters['dims'] = [0.30, 0.25]
    parameters['npts'] = [108, 90]
    parameters['deriv'] = ['period', 3]

    # Relaxation phantom
    R1, R2 = rlx_t1_t2(spin_system)
    mat_data = sio.loadmat(demodata_path('phantoms', 'letter_a.mat'))
    R1Ph = mat_data['R1Ph']
    R2Ph = mat_data['R2Ph']
    parameters['rlx_ph'] = [R1Ph, R2Ph]
    parameters['rlx_op'] = [R1, R2]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones(tuple(parameters['npts']))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(tuple(parameters['npts']))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Run the simulation
    mri = imaging(spin_system, phase_enc_2d, parameters)

    # Plotting, on a figure three times the default width
    # DIV: 7a8a5af3fcd90ddc8cb79a
    kfigure()
    scale_figure(np.array([3.0, 1.0]))
    plt.subplot(1, 3, 1)
    mri_2d_plot(mri, parameters, 'image')
    ktitle('recorded image')
    plt.subplot(1, 3, 2)
    mri_2d_plot(R1Ph, parameters, 'phantom')
    ktitle(r'$R_1$ phantom')
    plt.subplot(1, 3, 3)
    mri_2d_plot(R2Ph, parameters, 'phantom')
    ktitle(r'$R_2$ phantom')
    plt.show()

    spinach_capture(mri=mri)


if __name__ == '__main__':
    phase_encoding_2d()
