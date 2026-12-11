"""
DPFGSE water suppression example for a solution of GABA
in water. Gradients and soft pulses are done explicitly.

Simulation time: minutes, faster with a GPU.

Translated from dpfgse_signal_suppress.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    p.lally@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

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
    dpfgse_suppress,
    imaging,
    kfigure,
    plot_1d,
    pulse_shape,
    spinach_capture,
    state,
)


def dpfgse_signal_suppress():
    """DPFGSE water suppression for GABA in water."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H']

    # Magnet (Tesla)
    sys['magnet'] = 5.9

    # Chemical shifts (ppm)
    inter = {}
    inter['zeeman'] = {'scalar': [3.00, 3.00, 1.88, 1.88, 2.28, 2.28, 4.80]}

    # J-couplings (Hz)
    n = 7
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][2] = 7.36
    inter['coupling']['scalar'][0][3] = 7.36
    inter['coupling']['scalar'][1][2] = 7.36
    inter['coupling']['scalar'][1][3] = 7.36
    inter['coupling']['scalar'][2][4] = 7.58
    inter['coupling']['scalar'][2][5] = 7.58
    inter['coupling']['scalar'][3][4] = 7.58
    inter['coupling']['scalar'][3][5] = 7.58
    inter['coupling']['scalar'][6][6] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Disable path tracing and Krylov
    sys['disable'] = ['pt', 'krylov']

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
    parameters['offset'] = 800
    parameters['sweep'] = 1200
    parameters['npoints'] = 512
    parameters['zerofill'] = 2048
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 1
    parameters['g_amp'] = [1e-3, 1.5e-3]
    parameters['g_dur'] = 1e-3

    # 180-degree shaped pulse on water
    pulse_nsteps = 10
    parameters['max_rank'] = 2
    parameters['rf_phi'] = 0
    parameters['rf_frq_list'] = 1220 * np.ones(pulse_nsteps)
    parameters['rf_amp_list'] = 2 * np.pi * 1700 * pulse_shape('gaussian', pulse_nsteps)
    parameters['rf_dur_list'] = (2e-3 / pulse_nsteps) * np.ones(pulse_nsteps)

    # Sample geometry
    parameters['dims'] = 0.30
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 3]

    # Relaxation phantoms and operators
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # No diffusion or flow
    parameters['u'] = np.zeros((parameters['npts'], 1))
    parameters['diff'] = 0

    # Run simulation
    fid = imaging(spin_system, dpfgse_suppress, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Run the Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    dpfgse_signal_suppress()
