"""
2D diffusion weighted image with an arbitrary geometric
pattern serving as diffusion coefficient distribution.

Simulation time: minutes, faster with a GPU.

Translated from diffusion_weighted_2d.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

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
    scale_figure,
    spinach_capture,
    state,
)


def diffusion_weighted_2d():
    """2D diffusion weighted imaging example."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, gradient amplitudes in T/m
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0.0
    parameters['image_size'] = [101, 105]
    parameters['diff_g_amp'] = [1e-3, 1e-3]
    parameters['ro_grad_amp'] = 4.3e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters['pe_grad_amp'] = 3.8e-3
    parameters['pe_grad_dur'] = 1e-3
    parameters['t_echo'] = 1e-2

    # Sample geometry
    parameters['dims'] = [0.30, 0.25]
    parameters['npts'] = [90, 108]
    parameters['deriv'] = ['period', 3]

    # Relaxation phantoms and operators
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones(tuple(parameters['npts']))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(tuple(parameters['npts']))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion and flow
    parameters['u'] = np.zeros(parameters['npts'])
    parameters['v'] = np.zeros(parameters['npts'])

    # Load diffusion pattern
    pattern = sio.loadmat(demodata_path('phantoms', 'pattern.mat'))['pattern']

    # 2D diffusion tensor field
    parameters['dxx'] = 1e-3 * pattern
    parameters['dxy'] = np.zeros(parameters['npts'])
    parameters['dyx'] = np.zeros(parameters['npts'])
    parameters['dyy'] = 1e-3 * pattern

    # Run the simulation
    mri = imaging(spin_system, phase_enc_2d, parameters)

    # Plotting, on a figure twice the default width
    kfigure()
    scale_figure(np.array([2.0, 1.0]))
    plt.subplot(1, 2, 1)
    mri_2d_plot(mri, parameters, 'image')
    ktitle('diff.-weighted image')
    plt.subplot(1, 2, 2)
    mri_2d_plot(pattern, parameters, 'phantom')
    ktitle('diff. coeff. distribution')
    plt.show()

    spinach_capture(mri=mri)


if __name__ == '__main__':
    diffusion_weighted_2d()
