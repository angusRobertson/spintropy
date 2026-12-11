"""
Oneshot DOSY pulse sequence for a system of three coupled
spins with different relaxation rates.

Timing: minutes on NVidia Tesla A100, much longer on CPU

Translated from dosy_oneshot_1.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    dosy_oneshot,
    imaging,
    kfigure,
    plot_1d,
    relaxation,
    spinach_capture,
    state,
)


def dosy_oneshot_1():
    """Oneshot DOSY for three coupled spins with relaxation."""

    # Magnetic field, Tesla
    sys = {}
    sys['magnet'] = 11.7428

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [4.70, 3.50, 1.50]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 15
    inter['coupling']['scalar'][1][2] = 15
    inter['coupling']['scalar'][0][2] = 10
    inter['coupling']['scalar'][2][2] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory parameters
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['r1_rates'] = [1.0 / 0.1952, 1.0 / 0.2100, 1.0 / 0.2500]
    inter['r2_rates'] = [1.0 / 0.1602, 1.0 / 0.1802, 1.0 / 0.1902]

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt']
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Acquisition parameters, sweep and offset in Hz
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['sweep'] = 5000
    parameters['npoints'] = 1024
    parameters['zerofill'] = 32768
    parameters['axis_units'] = 'ppm'
    parameters['offset'] = 2497.78

    # Sample geometry, length in m
    parameters['dims'] = 0.015
    parameters['npts'] = 5000
    parameters['deriv'] = ['period', 7]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L-', '1H')]

    # Diffusion, m^2/s
    parameters['diff'] = 18.55e-10

    # Gradient parameters, amplitude in T/m
    parameters['g_amp'] = 0.255
    parameters['kappa'] = 0.2

    # Timing parameters, seconds
    parameters['g_dur'] = 0.001
    parameters['del'] = 0.05
    parameters['g_stab_del'] = 0.0005

    # Call the sequence in the imaging context
    fid = imaging(spin_system, dosy_oneshot, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, -np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    dosy_oneshot_1()
