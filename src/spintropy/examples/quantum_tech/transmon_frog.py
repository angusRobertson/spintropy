"""
Basic implementation of a Frequency Robust Gate (FROG) for a single
transmon, based on:

    https://doi.org/10.48550/arXiv.2511.22580

Ensemble GRAPE optimisation with a distribution of control powers and
excess amplitude penalty.

Translated from transmon_frog.m

Calculation time: minutes

MATLAB implementation author(s):

    c.musselwhite@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    hilb2liouv,
    operator,
    optimcon,
    spinach_capture,
    state,
)


@add_citation('Wright2025', 'Transmon gates robust to parameter fluctuations')
def transmon_frog():
    """Frequency robust gate (FROG) optimisation for a single transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3']

    # Rotating frame transmon parameters
    inter = {'modes': {'frqs': [0.5e6]}}
    inter['modes']['anharms'] = [-295.1e6]

    # Formalism and basis
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: 3fc88aa4f0d23bddf1dc46
    H, _ = hamiltonian(assume(spin_system, 'cavity'), 'comm')

    # Build the intial control pulses (FROG)
    nsteps = 224
    t_g = 112e-9
    t = np.linspace(0, t_g, nsteps)
    Fa = np.array([-0.6137, -0.0247, 0.0742, 0.0507, 0.0149])
    Fb = np.array([-0.0106, 0.0334, 0.0579, 0.0140, -0.0416])
    omega_x = np.zeros(nsteps)
    omega_y = np.zeros(nsteps)
    for n in range(1, len(Fa) + 1):
        omega_x = omega_x + Fa[n - 1] * np.sin((((2 * n) - 1) * np.pi * t) / t_g)
        omega_y = omega_y + Fb[n - 1] * np.sin((2 * n * np.pi * t) / t_g)

    # Quadrature control operators
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    Cx = (Cr + An) / 2
    Cy = 1j * (Cr - An) / 2

    # Source and destination states
    psi_targ = np.array([[1.0], [-1j], [0.0]]) / np.sqrt(2)
    rho_init = state(spin_system, 'BL1', 0)

    # DIV: c58b0880514bebd2c588a8
    rho_targ = hilb2liouv(psi_targ @ psi_targ.conj().T, 'statevec')

    # DIV: 6376833fe21a0e1e6807aa
    rho_init = rho_init / spnorm(rho_init)
    rho_targ = rho_targ / np.linalg.norm(rho_targ, 2)

    # Define control parameters
    control = {}

    # Isotopes
    control['isotopes'] = ['T3']

    # Channel map
    control['channels'] = [1, 1]

    # Drift
    control['drifts'] = [[H]]

    # Control
    control['operators'] = [Cx, Cy]

    # Starting state
    control['rho_init'] = [rho_init]

    # Destination state
    control['rho_targ'] = [rho_targ]

    # Pulse power ensemble
    control['pwr_levels'] = 2 * np.pi * np.array([15e6, 16e6, 17e6, 18e6, 19e6])

    # Slice durations
    control['pulse_dt'] = (t_g / nsteps) * np.ones(nsteps)

    # Penalties
    control['penalties'] = ['SNSA']

    # Penalty weights
    control['p_weights'] = 0.01

    # Optimisation method
    control['method'] = 'goodwin'

    # Termination condition
    control['max_iter'] = 50

    # Plots during optimisation
    control['plotting'] = ['xy_controls', 'spectrogram', 'robustness']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    pulse = np.vstack([omega_x, omega_y])

    # Run the optimisation
    fmaxnewton(spin_system, grape_xy, pulse)

    # Record the quantities this example computes for parity comparison
    spinach_capture(omega_x=omega_x, omega_y=omega_y, H=H, pulse=pulse)


if __name__ == '__main__':
    transmon_frog()
