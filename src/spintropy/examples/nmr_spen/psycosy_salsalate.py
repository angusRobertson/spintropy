"""
PSYCOSY of one salsalate ring.

Translated from psycosy_salsalate.m

Calculation time: minutes on NVidia Tesla A100, much longer on CPU

MATLAB implementation author(s):

    a.m.kenwright@durham.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft2, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    imaging,
    kfigure,
    plot_2d,
    psycosy,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)


def psycosy_salsalate():
    """PSYCOSY of one salsalate ring."""

    # Magnet
    sys = {}
    sys['magnet'] = 14.1

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H']

    # Interactions
    inter = {}
    inter['zeeman'] = {'scalar': [8.14, 7.44, 7.71, 7.28, 7.60]}
    n = 5
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 7.9
    inter['coupling']['scalar'][1][2] = 7.5
    inter['coupling']['scalar'][2][3] = 8.1
    inter['coupling']['scalar'][0][2] = 1.6
    inter['coupling']['scalar'][3][1] = 1.2
    inter['coupling']['scalar'][4][1] = 0
    inter['coupling']['scalar'][4][4] = 0

    # Algorithmic options ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0, 'merge_dim': 500}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry, length in m
    parameters = {}
    parameters['dims'] = 0.015
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 3]

    # Diffusion and flow
    parameters['u'] = np.zeros((parameters['npts'], 1))
    parameters['diff'] = 0

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Sequence parameters, mixing time in seconds, gradient amplitude in T/m
    parameters['offset'] = 4620
    parameters['sweep'] = 720
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [1024, 1024]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['tmix'] = 110e-3
    parameters['gamp'] = 1e-2

    # Saltire chirp parameters: flip angle (degrees), pulse width (s), gradient
    # duration (s), sweep width (Hz), number of points and smoothing factor
    parameters['sal_ang'] = 20
    parameters['sal_dur'] = 0.015
    parameters['sal_del'] = 0.05
    parameters['sal_swp'] = 10000
    parameters['sal_npt'] = 250
    parameters['sal_smf'] = 20

    # Simulation
    fid = imaging(spin_system, psycosy, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin'], ['sqsin']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    psycosy_salsalate()
