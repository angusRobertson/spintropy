"""
Broadband inversion pulse design for liquid-state NMR. Reproduces,
using Spinach, the second example from:

            http://dx.doi.org/10.1016/j.jmr.2008.11.020

A single proton is considered in the rotating frame with multiple
transmitter offsets (or chemical shifts). The goal is to design a
600 us broadband inversion pulse (1 us slices) that performs:

                           I_z  ->  -I_z

uniformly over a frequency offset range of +/-50 kHz; controls are
Cartesian (Lx, Ly) operators in the rotating frame.

Translated from bb_inversion_pulse.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    shaped_pulse_xy,
    state,
)


@add_citation('Tosner2009', 'Optimal control pulses in SIMPSON')
def bb_inversion_pulse():
    """Broadband inversion pulse designed by GRAPE."""

    # Magnetic field (Tesla)
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H']

    # Chemical shift (ppm)
    inter = {'zeeman': {'scalar': [0.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial and target states
    Sz = state(spin_system, 'Lz', 0)
    Sz = Sz / spnorm(Sz)

    # Control and offset operators
    LxH = operator(spin_system, 'Lx', 0)
    LyH = operator(spin_system, 'Ly', 0)
    LzH = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Control data structure
    control = {}

    # Isotopes
    control['isotopes'] = ['1H']

    # Channel map
    control['channels'] = [1, 1]

    # Drift Hamiltonian
    control['drifts'] = [[H]]

    # Control operators
    control['operators'] = [LxH, LyH]

    # Offset operator
    control['off_ops'] = [LzH]

    # As per the paper
    control['offsets'] = [np.linspace(-50e3, 50e3, 101)]

    # Initial state
    # DIV: 3e44f8e3b71362bb2156df
    control['rho_init'] = [Sz]

    # Target state
    control['rho_targ'] = [-Sz]

    # As per the paper
    control['pulse_dt'] = 1e-6 * np.ones(600)

    # As per the paper
    control['pwr_levels'] = 2 * np.pi * 10e3

    # Penalties
    control['penalties'] = ['NS', 'SNSA']

    # Penalty weights
    control['p_weights'] = [0.01, 10]

    # Optimiser
    control['method'] = 'lbfgs'

    # Max iterations
    control['max_iter'] = 200

    # Visual diagnostics
    control['plotting'] = ['phi_controls', 'amp_controls', 'robustness', 'spectrogram']

    # Random guess
    guess = np.random.randn(2, 600) / 10

    # Optimisation
    spin_system = optimcon(spin_system, control)
    # KEEP: 95612c530f65b6a73910c7
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Return to physical units
    rf_scale = np.mean(control['pwr_levels'])
    CLx = rf_scale * xy_profile[0, :]
    CLy = rf_scale * xy_profile[1, :]

    # Offset grid for verification
    offs_hz = np.linspace(-100e3, 100e3, 201)
    inv_eff = np.zeros(offs_hz.shape)

    # Test simulation
    # DIV: 27129ea6708f7e71715ab7
    for k in range(offs_hz.size):
        # Add the offset term
        Hd = H + 2 * np.pi * offs_hz[k] * LzH

        # Run the pulse
        # KEEP: c3edaec616bb6adbb3c85b
        rho_f, _, _ = shaped_pulse_xy(spin_system, Hd, [LxH, LyH], [CLx, CLy], control['pulse_dt'], Sz, 'expv-pwc')

        # Compute inversion efficiency
        # DIV: 8bec056fe816a19091f18e
        inv_eff[k] = -np.real(Sz.conj().T @ rho_f).item()

    # Plot the fidelity profile
    kfigure()
    plt.plot(offs_hz / 1e3, inv_eff)
    kgrid()
    kxlabel('offset, kHz')
    kylabel('fidelity')
    plt.xlim([-100, 100])
    plt.ylim([-1.1, 1.1])
    plt.show()


if __name__ == '__main__':
    bb_inversion_pulse()
