"""
Spiral K-space imaging example in 2D.

Translated from spiral_2d.m

Calculation time: minutes.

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
    mri_2d_plot,
    rlx_t1_t2,
    scale_figure,
    spinach_capture,
    spiral,
    state,
)


def spiral_2d():
    """2D spiral K-space imaging."""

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
    inter['r1_rates'] = [30]
    inter['r2_rates'] = [70]

    # Algorithmic options
    sys['disable'] = ['pt']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0.0
    parameters['grad_amp'] = 5e-2
    parameters['spiral_dur'] = 5e-3
    parameters['spiral_npts'] = 3000
    parameters['spiral_frq'] = 5e4
    parameters['t_echo'] = 0.050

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

    # Diffusion and flow
    parameters['u'] = np.zeros(parameters['npts'])
    parameters['v'] = np.zeros(parameters['npts'])
    parameters['diff'] = 0

    # Run the simulation
    mri = imaging(spin_system, spiral, parameters)

    # Translate gradients for plotting
    parameters['ro_grad_dur'] = parameters['spiral_dur'] / np.sqrt(parameters['spiral_npts']) / 2
    parameters['pe_grad_dur'] = parameters['spiral_dur'] / np.sqrt(parameters['spiral_npts']) / 4
    parameters['ro_grad_amp'] = parameters['grad_amp']
    parameters['pe_grad_amp'] = parameters['grad_amp']

    # Plotting
    # DIV: 90d75bd3341943eba9dd9b
    kfigure()
    scale_figure(np.array([3.0, 1.0]))
    plt.subplot(1, 3, 1)
    mri_2d_plot(mri, parameters, 'image')
    plt.title('recorded image')
    plt.subplot(1, 3, 2)
    mri_2d_plot(R1Ph, parameters, 'phantom')
    plt.title('R1 phantom')
    plt.subplot(1, 3, 3)
    mri_2d_plot(R2Ph, parameters, 'phantom')
    plt.title('R2 phantom')
    plt.show()

    spinach_capture(mri=mri)


if __name__ == '__main__':
    spiral_2d()
