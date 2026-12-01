"""
PRESS excitation profile in three dimensions with tilted
gradient system. Change the frequency under Pulse Parame-
ters to move the hot spot through the sample.

Simulation time: hours, faster with a GPU.

Translated from press_3d_example.m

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
    basis,
    create,
    imaging,
    kfigure,
    kxlabel,
    kylabel,
    kzlabel,
    press_voxel_3d,
    relaxation,
    spinach_capture,
    state,
    volplot,
)


def press_3d_example():
    """3D PRESS excitation profile with tilted gradients."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 3.0

    # Spin systems
    sys['isotopes'] = ['1H', '1H']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.5, 3.7]}

    # J-couplings
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable path tracing
    sys['disable'] = ['pt']

    # This is here essential
    sys['enable'] = ['polyadic']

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
    parameters['ss_grad_amp'] = [25e-3, 25e-3, 25e-3]
    parameters['image_size'] = [101, 103, 105]
    parameters['sp_grad_amp'] = 5e-3
    parameters['sp_grad_dur'] = 5e-4

    # Pulse parameters (lists for 3D)
    parameters['rf_phi'] = [np.pi / 2, np.pi / 2, np.pi / 2]
    parameters['rf_frq_list'] = [-30e3, +30e3, -50e3]
    parameters['rf_amp_list'] = [2 * np.pi * 5000, 2 * np.pi * 5000, 2 * np.pi * 5000]
    parameters['rf_dur_list'] = [0.5e-4, 1.0e-4, 1.0e-4]
    parameters['max_rank'] = [2, 2, 2]

    # Sample geometry
    parameters['dims'] = [0.30, 0.25, 0.27]
    parameters['npts'] = [108, 90, 111]
    parameters['deriv'] = ['period', 3]
    parameters['grad_angles'] = [np.pi / 3, np.pi / 4, np.pi / 5]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros(parameters['npts'])]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones(parameters['npts'])]
    parameters['rho0_st'] = [state(spin_system, 'Lz', 'all')]
    parameters['coil_ph'] = [np.ones(parameters['npts'])]
    parameters['coil_st'] = [state(spin_system, 'L+', 'all')]

    # Run voxel selection diagnostics
    phan = imaging(spin_system, press_voxel_3d, parameters)

    # Plotting
    dims = parameters['dims']
    # DIV: 1f0f569bff73f26af5aa3d
    kfigure()
    volplot(phan, [-dims[0] / 2, dims[0] / 2, -dims[1] / 2, dims[1] / 2, -dims[2] / 2, dims[2] / 2])
    kxlabel('FOV1 / m')
    kylabel('FOV2 / m')
    kzlabel('FOV3 / m')
    plt.show()

    spinach_capture(phan=phan)


if __name__ == '__main__':
    press_3d_example()
