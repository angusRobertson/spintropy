"""
Probe circuit response effect on the accuracy of the deuterium
pre-phasing pulse designed to set deuterium magnetisation in a
-CD3 group of alanine up for rephasing 100 microseconds after
the pulse is finished.

The system is assumed to be a powder (100 orientations) with a
B1 distribution (from 40 to 60 kHz per channel).

Piecewise-linear GRAPE pulse is used.

Translated from rlc_response_3.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    marina.carravetta@soton.ac.uk
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    create,
    kfigure,
    basis,
    state,
    operator,
    anas2mat,
    optimcon,
    fmaxnewton,
    grape_xy,
    drifts,
    powder,
    restrans,
    spin,
)


def rlc_response_3():
    """PWL GRAPE with RLC response distortion visualisation."""

    # 600 MHz magnet
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['2H']

    # Alanine CD3 NQI parameters
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = anas2mat(0, 40e3, 0, 0, 0, 0)

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Powder context parameters
    parameters = {}
    parameters['spins'] = ['2H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['rframes'] = [['2H', 2]]
    parameters['verbose'] = 0

    # Drift Liouvillians for the ensemble
    control = {}
    control['drifts'], _ = drifts(spin_system, powder, parameters, 'labframe')

    # Set up and normalise the initial state
    rho_init = state(spin_system, 'Lz', '2H')
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, 'Lx', '2H')
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get control operators
    Lx = operator(spin_system, 'Lx', '2H')
    Ly = operator(spin_system, 'Ly', '2H')

    # Define control parameters: isotopes, channel map, controls and states
    control['isotopes'] = ['2H']
    control['channels'] = [1, 1]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Power levels, slice duration grid, optimisation method and maximum iterations
    control['pwr_levels'] = 2 * np.pi * np.array([40, 45, 50, 55, 60]) * 1e3
    control['pulse_dt'] = 2e-6 * np.ones(75)
    control['method'] = 'lbfgs'
    control['max_iter'] = 100

    # Dead time, penalty types and weights, piecewise-linear integrator
    control['dead_time'] = 100e-6
    control['penalties'] = ['NS']
    control['p_weights'] = 1
    control['integrator'] = 'trapezium'

    # Freeze the edges (76 knot points for 75 intervals)
    control['freeze'] = np.zeros((2, 76), dtype=bool)
    control['freeze'][:, 0:4] = True
    control['freeze'][:, -4:] = True

    # Plotting options
    control['plotting'] = ['xy_controls', 'robustness', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Waveform guess with zeros at the edges
    guess = np.random.randn(2, 76) / 10
    guess[:, 0:4] = 0
    guess[:, -4:] = 0

    # Run the optimisation
    pulse_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Get Cartesian components
    CLx = np.mean(control['pwr_levels']) * pulse_profile[0, :]
    CLy = np.mean(control['pwr_levels']) * pulse_profile[1, :]

    # Apply RLC response distortion by a probe circuit with Q = 200
    _, gamma_2H, _ = spin('2H')
    kfigure()
    restrans(CLx, CLy, control['pulse_dt'][0], sys['magnet'] * gamma_2H, 200, 'pwl_tsc', 100, diagnostic_plot=True)


if __name__ == '__main__':
    rlc_response_3()
