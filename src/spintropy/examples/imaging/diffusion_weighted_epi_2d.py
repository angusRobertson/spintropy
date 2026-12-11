"""
2D echo planar imaging example in the presence of isotropic diffusion.
Stejskal-Tanner SE echo planar diffusion-weighted pulse sequence from
Figure 1 in (https://doi.org/10.1148/radiol.09090021).

Simulation time: minutes, faster with a GPU.

Translated from diffusion_weighted_epi_2d.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    epi_2d,
    imaging,
    kfigure,
    ktitle,
    mri_2d_plot,
    phantoms,
    rlx_t1_t2,
    scale_figure,
    spinach_capture,
    state,
)


@add_citation('Taouli2010', 'Diffusion-weighted echo planar imaging sequence')
def diffusion_weighted_epi_2d():
    """2D echo planar imaging with Stejskal-Tanner diffusion weighting."""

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
    inter['r1_rates'] = [1.0]
    inter['r2_rates'] = [1.0]

    # Disable path tracing
    sys['disable'] = ['pt']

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
    parameters['ro_grad_amp'] = 5.3e-3
    parameters['pe_grad_amp'] = 4.8e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters['pe_grad_dur'] = 2e-3
    parameters['diff_g_amp'] = [1e-3, 1e-3]
    parameters['diff_g_dur'] = 1e-2

    # Relaxation superoperators
    R1Op, R2Op = rlx_t1_t2(spin_system)

    # Phantom library call
    R1Ph, R2Ph, PDPh, dims, npts = phantoms('brain-medres')
    R1Ph = R1Ph[:, :, 49]
    R2Ph = R2Ph[:, :, 49]
    PDPh = PDPh[:, :, 49]

    # Sample geometry
    parameters['dims'] = [dims[0], dims[1]]
    parameters['npts'] = [npts[0], npts[1]]
    parameters['deriv'] = ['period', 3]

    # Relaxation phantoms
    parameters['rlx_ph'] = [R1Ph, R2Ph]
    parameters['rlx_op'] = [R1Op, R2Op]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [PDPh]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(parameters['npts'])]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # 2D diffusion tensor field
    parameters['dxx'] = 1e-4 * np.ones(parameters['npts'])
    parameters['dxy'] = np.zeros(parameters['npts'])
    parameters['dyx'] = np.zeros(parameters['npts'])
    parameters['dyy'] = 1e-4 * np.ones(parameters['npts'])

    # Run the simulation
    mri = imaging(spin_system, epi_2d, parameters)

    # For FOV calculation, G{1} is effectively halved
    parameters['pe_grad_amp'] = parameters['pe_grad_amp'] / 2

    # Plotting, on a figure two and a half times the default width
    kfigure()
    scale_figure(np.array([2.5, 1.0]))
    plt.subplot(1, 3, 1)
    mri_2d_plot(mri, parameters, 'image')
    ktitle('recorded image')
    plt.subplot(1, 3, 2)
    mri_2d_plot(R1Ph, parameters, 'phantom')
    ktitle('R1 phantom')
    plt.subplot(1, 3, 3)
    mri_2d_plot(R2Ph, parameters, 'phantom')
    ktitle('R2 phantom')
    plt.show()

    spinach_capture(mri=mri, R1Ph=R1Ph, R2Ph=R2Ph)


if __name__ == '__main__':
    diffusion_weighted_epi_2d()
