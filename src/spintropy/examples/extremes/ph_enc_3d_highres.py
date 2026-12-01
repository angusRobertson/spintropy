"""
Slice selection in 3D followed by phase-encoded imaging
of the resulting slice. This simulation fills up a system
with eight H200 GPUs and 4 TB of RAM.

Simulation time: you hope and pray this even starts;
                 if it does, then hours.

Translated from ph_enc_3d_highres.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft2, fftshift, ifftshift

from spintropy import (
    apodisation,
    basis,
    create,
    imaging,
    kfigure,
    ktitle,
    mri_2d_plot,
    phantoms,
    phase_enc_3d,
    pulse_shape,
    rlx_t1_t2,
    scale_figure,
    spinach_capture,
    state,
    volplot,
)

import matplotlib.pyplot as plt


def ph_enc_3d_highres():
    """3D slice selection followed by phase-encoded imaging."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1.0]
    inter['r2_rates'] = [1.0]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'diagonal'

    # Disable path tracing
    sys['disable'] = ['pt']

    # This needs a GPU ('gpu' may be added to the list)
    sys['enable'] = ['greedy', 'polyadic']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get phantom from library
    R1_Ph, R2_Ph, PD_Ph, dims, npts = phantoms('brain-highres')

    # Sample settings
    parameters = {}
    parameters['dims'] = dims
    parameters['npts'] = npts
    parameters['deriv'] = ['period', 3]
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0

    # Relaxation operators and phantoms
    R1, R2 = rlx_t1_t2(spin_system)
    parameters['rlx_op'] = [R1, R2]
    parameters['rlx_ph'] = [R1_Ph, R2_Ph]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [PD_Ph]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(tuple(npts))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion and flow
    parameters['u'] = np.zeros(tuple(npts))
    parameters['v'] = np.zeros(tuple(npts))
    parameters['w'] = np.zeros(tuple(npts))
    parameters['diff'] = 0

    # Pulse phase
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

    # Imaging parameters, gradient amplitudes in T/m
    parameters['image_size'] = [129, 129]
    parameters['ss_grad_amp'] = 32.0e-3
    parameters['ss_grad_dur'] = 1.0e-4
    parameters['pe_grad_amp'] = 32.0e-3
    parameters['pe_grad_dur'] = 2.0e-4
    parameters['ro_grad_amp'] = 32.0e-3
    parameters['ro_grad_dur'] = 3.0e-4
    parameters['t_echo'] = 20e-3
    parameters['grad_angles'] = [np.pi / 3, np.pi / 4, np.pi / 5]

    # Draw phantom at high contrast
    kfigure()
    axis_ranges = np.zeros(6)
    axis_ranges[[0, 2, 4]] = -np.array(parameters['dims']) / 2
    axis_ranges[[1, 3, 5]] = +np.array(parameters['dims']) / 2
    volplot(R1_Ph, axis_ranges.tolist())
    ktitle(r'$R_1$ map in 3D')
    plt.draw()

    # Slice image using phase encoding sequence
    fid = imaging(spin_system, phase_enc_3d, parameters)

    # Plot k-space representation of the slice
    kfigure()
    scale_figure([2.0, 1.0])
    plt.subplot(1, 2, 1)
    mri_2d_plot(fid ** (1 / 4), parameters, 'k-space')
    ktitle(r'$k$-space representation')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin'], ['sqsin']])

    # Fourier transform
    mri = np.real(fftshift(fft2(ifftshift(fid))))

    # Plot real space representation of the slice
    plt.subplot(1, 2, 2)
    mri_2d_plot(mri, parameters, 'image')
    ktitle('real space representation')
    plt.show()

    spinach_capture(R1_Ph=R1_Ph, fid=fid, mri=mri)


if __name__ == '__main__':
    ph_enc_3d_highres()
