"""
Reproduction of the GOODCOP pulse design logic from
(https://doi.org/10.1038/s41467-018-05400-4) with
Bloch-Siegert corrections enabled in the optimiser
and simulator. The pulse enforces contracted-time
C-alpha evolution while inverting CO. The duration,
the RF ceiling, the time contraction factor, and the
two ensemble bands are those of Table 1 and the text
of the paper; the 53.2 ppm carrier is the one stated
in Supplementary Figure 5.

Translated from coote_goodcop.m

Calculation time: minutes

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.sparse.linalg import norm as spnorm

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    bloch_siegert,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    ppm2hz,
    shaped_pulse_xy,
    state,
    step,
)


@add_citation('Coote2018', 'BADCOP and GOODCOP decoupling pulses')
def coote_goodcop():
    """GOODCOP pulse design with Bloch-Siegert corrections."""

    # Magnetic field
    sys = {'magnet': 18.8}

    # Single-spin carbon model
    sys['isotopes'] = ['13C']
    inter = {'zeeman': {'scalar': [0.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get relevant operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')
    Lz = operator(spin_system, 'Lz', '13C')

    # Get and normalise relevant states
    Ix = state(spin_system, 'Lx', '13C')
    Ix = Ix / spnorm(Ix)
    Iy = state(spin_system, 'Ly', '13C')
    Iy = Iy / spnorm(Iy)
    Iz = state(spin_system, 'Lz', '13C')
    Iz = Iz / spnorm(Iz)

    # Drift Hamiltonian
    D, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Paper parameters
    carrier_ppm = 53.2
    alpha_scale = 0.90
    pulse_dur = 150e-6
    max_rf_hz = 15e3

    # Offset grids from the paper
    ca_ppm = np.linspace(35, 75, 100)
    co_ppm = np.linspace(165, 185, 30)

    # Convert to offset frequencies
    ca_hz = ppm2hz(ca_ppm - carrier_ppm, sys['magnet'], '13C')
    co_hz = ppm2hz(co_ppm - carrier_ppm, sys['magnet'], '13C')
    all_hz = np.concatenate([ca_hz, co_hz])

    # Build state pairs correlated to offset ensemble
    rho_init = [None] * all_hz.size
    rho_targ = [None] * all_hz.size
    for n in range(ca_hz.size):
        # DIV: 9638476d1be814fe19c91f
        if n % 2 == 0:
            rho_init[n] = Ix

        else:
            rho_init[n] = Iy

        rho_targ[n] = step(spin_system, 2 * np.pi * ca_hz[n] * Lz, rho_init[n], alpha_scale * pulse_dur)

    for n in range(co_hz.size):
        idx = ca_hz.size + n
        rho_init[idx] = Iz
        rho_targ[idx] = -Iz

    # Set up optimal control problem
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[D]]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = rho_init
    control['rho_targ'] = rho_targ
    control['pwr_levels'] = 2 * np.pi * max_rf_hz
    control['pulse_dt'] = (pulse_dur / 75) * np.ones(75)
    control['offsets'] = [all_hz]
    control['off_ops'] = [Lz]
    control['method'] = 'lbfgs'
    control['max_iter'] = 200
    control['ens_corrs'] = ['rho_ens']

    # Enable BSS corrections
    control['bsiegert'] = True

    # Spinach housekeeping
    # DIV: f7f643d7ee9f475ac0b012
    spin_system_bs = optimcon(deepcopy(spin_system), control)

    # Optimise the waveform
    guess = np.random.randn(2, len(control['pulse_dt'])) / 8
    pulse_bs, _ = fmaxnewton(spin_system_bs, grape_xy, guess)
    pulse_bs = control['pwr_levels'] * pulse_bs
    pulse_bs = [pulse_bs[k, :] for k in range(2)]

    # Disable BSS corrections
    control['bsiegert'] = False

    # Spinach housekeeping
    # DIV: fed705f0d013c6ce7867c0
    spin_system_nobs = optimcon(deepcopy(spin_system), control)

    # Optimise the waveform
    pulse_nobs, _ = fmaxnewton(spin_system_nobs, grape_xy, guess)
    pulse_nobs = control['pwr_levels'] * pulse_nobs
    pulse_nobs = [pulse_nobs[k, :] for k in range(2)]

    # Validate on a dense ppm grid
    eval_ppm = np.linspace(0, 200, 251)
    eval_hz = ppm2hz(eval_ppm - carrier_ppm, sys['magnet'], '13C')
    mz_bs = np.zeros(eval_hz.shape)
    mz_nobs = np.zeros(eval_hz.shape)
    for n in range(eval_hz.size):
        # Add the offset term
        Hn = D + 2 * np.pi * eval_hz[n] * Lz

        # Add Bloch-siegert virtual control channels to adapted pulse
        controls_aug, pulse_aug = bloch_siegert(spin_system_bs, [Lx, Ly], pulse_bs)

        # Run with the Bloch-Siegert physics present
        rho, _, _ = shaped_pulse_xy(spin_system_bs, Hn, controls_aug, pulse_aug, control['pulse_dt'], Iz, 'expv-pwc')

        # Get the fidelity
        # DIV: 5ab97b4e7476ece4400ac7
        mz_bs[n] = np.real((Iz.conj().T @ rho)[0, 0])

        # Add Bloch-siegert virtual control channels to unadapted pulse
        # KEEP: 476a88e14fcd7fa84077ac
        controls_aug, pulse_aug = bloch_siegert(spin_system_bs, [Lx, Ly], pulse_nobs)

        # Run with the Bloch-Siegert physics present
        rho, _, _ = shaped_pulse_xy(spin_system_bs, Hn, controls_aug, pulse_aug, control['pulse_dt'], Iz, 'expv-pwc')

        # Get the fidelity
        mz_nobs[n] = np.real((Iz.conj().T @ rho)[0, 0])

    # Plot the inversion profile
    kfigure()
    plt.plot(eval_ppm, mz_bs, linewidth=1.5)
    plt.plot(eval_ppm, mz_nobs, linewidth=1.5)
    kgrid()
    kxlabel('$^{13}$C chemical shift / ppm')
    kylabel('Final M$_Z$')
    ktitle('GOODCOP profile ')
    plt.legend(['BSS on', 'BSS off'], loc='best')
    # DIV: 911e8b9fcb66b72697c27b
    plt.gca().invert_xaxis()

    # DIV: fed91ac846cdb14b277c6b
    plt.show()


if __name__ == '__main__':
    coote_goodcop()
