"""
The first optimal control example from

      http://dx.doi.org/10.1016/j.jmr.2008.11.020

A heteronuclear two-spin system (1H-13C) with an scalar
and both nuclei set on resonance; the goal is to transfer
transverse magnetisation from proton to carbon:

                        Hx  ->  Cx

over a fixed evolution period T = 1/J.

Translated from coherence_transfer.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import add_citation, assume, basis, create, fmaxnewton, grape_xy, hamiltonian, operator, optimcon, state


@add_citation('Tosner2009', 'Optimal control pulses in SIMPSON')
def coherence_transfer():
    """Proton-to-carbon coherence transfer waveform designed by GRAPE."""

    # Magnetic field, Tesla
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H', '13C']

    # Chemical shifts, ppm
    inter = {'zeeman': {'scalar': [0.0, 0.0]}}

    # Scalar coupling, Hz
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 140

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial state: Lx on proton
    # DIV: fdb9c78d6fe4f77b414357
    rho_init = state(spin_system, ['Lx'], [0])
    rho_init = rho_init / spnorm(rho_init)

    # Target state: Lx on carbon
    rho_targ = state(spin_system, ['Lx'], [1])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Control operators
    LxH = operator(spin_system, 'Lx', 0)
    LyH = operator(spin_system, 'Ly', 0)
    LxC = operator(spin_system, 'Lx', 1)
    LyC = operator(spin_system, 'Ly', 1)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Control data structure
    control = {}

    # Isotopes
    control['isotopes'] = ['1H', '13C']

    # Channel map
    control['channels'] = [1, 1, 2, 2]

    # Drift Hamiltonian
    control['drifts'] = [[H]]

    # Control operators
    control['operators'] = [LxH, LyH, LxC, LyC]

    # Initial state
    control['rho_init'] = [rho_init]

    # Target state
    control['rho_targ'] = [rho_targ]

    # Duration 1/J, 150 points
    control['pulse_dt'] = (1 / (140 * 150)) * np.ones(150)

    # As per the paper
    control['pwr_levels'] = 2 * np.pi * np.linspace(10, 1000, 10)

    # Penalties
    control['penalties'] = ['NS']

    # Penalty weight
    control['p_weights'] = 0.01

    # Optimiser
    control['method'] = 'lbfgs'

    # Max iterations
    control['max_iter'] = 200

    # Visual diagnostics
    control['plotting'] = ['xy_controls', 'spectrogram', 'robustness']

    # Random initial guess
    # DIV: b50ec62ec2bac9d58d0b0a
    guess = np.random.rand(4, 150) / 10

    # Optimisation
    spin_system = optimcon(spin_system, control)
    # KEEP: 03a01a62bfec502994f244
    fmaxnewton(spin_system, grape_xy, guess)

    # Better plotting needed here


if __name__ == '__main__':
    coherence_transfer()
