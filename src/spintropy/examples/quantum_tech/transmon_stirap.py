"""
Basic single transmon system with Duffing model interactions,
parameters and model from:

        https://doi.org/10.1038/ncomms10628

Ensemble GRAPE optimisation with a distribution of control
powers and a penalty on excess power.

Translated from transmon_stirap.m

Calculation time: minutes

MATLAB implementation author(s):

    c.musselwhite@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    hilb2liouv,
    optimcon,
    spinach_capture,
    state,
)


@add_citation('Kumar2016', 'Transmon STIRAP model and parameters')
def transmon_stirap():
    """Ensemble GRAPE optimisation of a STIRAP pulse pair on a Duffing transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3']

    # Rotating frame ladder detunings
    # DIV: e586eb45e656a4331b96c5
    inter = {'modes': {'frqs': [10e6]}}
    inter['modes']['anharms'] = [-20e6]

    # Formalism and basis
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: 642ce8ba4de317d919a8df
    H, _ = hamiltonian(assume(spin_system, 'cavity'), 'comm')

    # Pulse power ensemble
    pwr_levels = 2 * np.pi * np.array([30e6, 35e6, 40e6, 45e6, 50e6])

    # Gaussian STIRAP pulse pair, normalised to the top power level
    t = 1e-9 * np.linspace(-150, 150, 300)
    ts = -90e-9
    sigma = 45e-9
    omega01 = 2 * np.pi * 43.4e6 / np.max(pwr_levels)
    omega12 = 2 * np.pi * 38.2e6 / np.max(pwr_levels)
    omega01_t = omega01 * np.exp(-((t**2) / (2 * sigma**2)))
    omega12_t = omega12 * np.exp(-(((t - (ts / 2)) ** 2) / (2 * sigma**2)))

    # Build control operators
    # KEEP: 738aa624d262f776e12d05
    # fmt: off
    H01 = sps.csc_matrix(np.array([[0.0, 1.0, 0.0],
                                   [1.0, 0.0, 0.0],
                                   [0.0, 0.0, 0.0]]) / 2)
    H12 = sps.csc_matrix(np.array([[0.0, 0.0, 0.0],
                                   [0.0, 0.0, 1.0],
                                   [0.0, 1.0, 0.0]]) / 2)
    # fmt: on

    # Build source and destination states
    rho_init = state(spin_system, 'BL1', 0)
    rho_targ = state(spin_system, 'BL3', 0)
    rho_init = rho_init / sps.linalg.norm(rho_init, 'fro')
    rho_targ = rho_targ / sps.linalg.norm(rho_targ, 'fro')

    # Define control parameters
    control = {}

    # Isotopes
    control['isotopes'] = ['T3']

    # Channel map
    control['channels'] = [1, 1]

    # Drift
    control['drifts'] = [[H]]

    # Controls
    control['operators'] = [hilb2liouv(H01, 'comm'), hilb2liouv(H12, 'comm')]

    # Starting state
    control['rho_init'] = [rho_init]

    # Destination state
    control['rho_targ'] = [rho_targ]

    # Pulse power ensemble
    control['pwr_levels'] = pwr_levels

    # Slice durations
    control['pulse_dt'] = (t[1] - t[0]) * np.ones(300)

    # Penalties
    control['penalties'] = ['SNSA']

    # Penalty weights
    control['p_weights'] = 1.0

    # Optimisation method
    control['method'] = 'goodwin'

    # Termination condition
    control['max_iter'] = 50

    # Plots during optimisation
    control['plotting'] = ['xy_controls', 'spectrogram', 'robustness']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Gaussian pulse pair as the initial guess
    pulse = np.vstack([omega01_t, omega12_t])

    # Run the optimisation, get normalised pulse
    fmaxnewton(spin_system, grape_xy, pulse)

    # Record the drift and the initial guess for parity comparison
    # DIV: a1f84fa2def30b29c80133
    spinach_capture(H=H, pulse=pulse)


if __name__ == '__main__':
    transmon_stirap()
