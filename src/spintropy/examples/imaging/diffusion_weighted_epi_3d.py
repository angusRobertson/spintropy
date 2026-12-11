"""
Three-dimensional echo planar imaging in the presence
of realistic diffusion.

Simulation time: hours, faster with a GPU.

Translated from diffusion_weighted_epi_3d.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft2, fftshift, ifftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    epi_3d,
    imaging,
    kfigure,
    ktitle,
    mri_2d_plot,
    phantoms,
    pulse_shape,
    rlx_t1_t2,
    scale_figure,
    spinach_capture,
    state,
    volplot,
)


def diffusion_weighted_epi_3d():
    """3D echo planar imaging with realistic diffusion."""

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

    # Greedy memory mode (add 'gpu' if available)
    sys['enable'] = ['zte', 'greedy']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Pulse phase
    parameters = {}
    parameters['rf_phi'] = np.pi / 2

    # Number of steps in the pulse
    pulse_nsteps = 50

    # Overall pulse duration
    pulse_time = 2.0e-4

    # Slice selection pulse frequency table
    parameters['rf_frq_list'] = -5e3 * np.ones(pulse_nsteps)

    # Slice selection pulse amplitude table
    parameters['rf_amp_list'] = 2 * np.pi * 7500 * pulse_shape('gaussian', pulse_nsteps)

    # Slice selection pulse duration table
    parameters['rf_dur_list'] = (pulse_time / pulse_nsteps) * np.ones(pulse_nsteps)

    # Sequence parameters, gradient amplitudes in T/m
    parameters['image_size'] = [201, 201]
    parameters['ss_grad_amp'] = 32.0e-3
    parameters['ss_grad_dur'] = 1.0e-3
    parameters['ro_grad_amp'] = 5.3e-3
    parameters['pe_grad_amp'] = 4.8e-3
    parameters['ro_grad_dur'] = 4e-3
    parameters['pe_grad_dur'] = 4e-3
    parameters['t_echo'] = 20e-3
    parameters['grad_angles'] = [np.pi / 3, np.pi / 4, np.pi / 5]
    parameters['diff_g_amp'] = [1e-3, 1e-3, 1e-3]

    # Phantom library call
    R1_Ph, R2_Ph, PD_Ph, dims, npts = phantoms('brain-medres')

    # Sample settings
    parameters['dims'] = dims
    parameters['npts'] = npts
    parameters['deriv'] = ['period', 3]
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0

    # Relaxation phantom
    R1, R2 = rlx_t1_t2(spin_system)
    parameters['rlx_op'] = [R1, R2]
    parameters['rlx_ph'] = [R1_Ph, R2_Ph]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [PD_Ph]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(tuple(npts))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # 3D diffusion tensor field
    parameters['dxx'] = 2e-5 * np.ones(npts)
    parameters['dxy'] = np.zeros(npts)
    parameters['dxz'] = np.zeros(npts)
    parameters['dyx'] = np.zeros(npts)
    parameters['dyy'] = 2e-5 * np.ones(npts)
    parameters['dyz'] = np.zeros(npts)
    parameters['dzx'] = np.zeros(npts)
    parameters['dzy'] = np.zeros(npts)
    parameters['dzz'] = 2e-5 * np.ones(npts)

    # Draw the phantom
    kfigure()
    dims_range = np.zeros(6)
    dims_range[[0, 2, 4]] = -np.array(dims) / 2
    dims_range[[1, 3, 5]] = +np.array(dims) / 2
    volplot(R1_Ph, dims_range.tolist())
    ktitle(r'$R_1$ map in 3D')
    plt.draw()

    # Run the simulation
    fid = imaging(spin_system, epi_3d, parameters)

    # For FOV and k-space extent, G{1} is effectively halved
    parameters['pe_grad_amp'] = parameters['pe_grad_amp'] / 2

    # Plot k-space representation of the slice,
    # the **(1/4) improves fringe visibility
    fig = kfigure()
    scale_figure(np.array([2.0, 1.0]))
    ax1, ax2 = fig.subplots(1, 2)
    plt.sca(ax1)
    mri_2d_plot(fid ** (1 / 4), parameters, 'k-space')
    ktitle(r'$k$-space representation')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin'], ['sqsin']])

    # Fourier transform
    mri = np.real(fftshift(fft2(ifftshift(fid))))

    # Plot real space representation of the slice
    plt.sca(ax2)
    mri_2d_plot(mri, parameters, 'image')
    ktitle('real space representation')
    plt.show()

    spinach_capture(R1_Ph=R1_Ph, fid=fid, mri=mri)


if __name__ == '__main__':
    diffusion_weighted_epi_3d()
