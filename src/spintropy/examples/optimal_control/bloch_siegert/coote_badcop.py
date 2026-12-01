"""
Reproduction of BADCOP-style selective decoupling logic
from (https://doi.org/10.1038/s41467-018-05400-4) with
Bloch-Siegert corrections enabled in the optimiser and
simulator. BADCOP1, BADCOP2, and BADCOP3 are designed
and validated. Durations, RF ceilings, the contraction
factor, and the inversion bands are those of Table 1
and the text of the paper, and the 53.2 ppm carrier is
the one stated in Supplementary Figure 5. Only BADCOP2
and BADCOP3 are asked to preserve C-beta magnetisation
outside their inversion band.

Translated from coote_badcop.m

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
    klegend,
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
def coote_badcop():
    """BADCOP selective decoupling pulses with Bloch-Siegert corrections."""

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
    alpha_scale = 0.91
    pulse_dur = 1e-3
    ca_ppm = np.linspace(40, 72, 100)
    co_ppm = np.linspace(165, 185, 30)
    ca_hz = ppm2hz(ca_ppm - carrier_ppm, sys['magnet'], '13C')
    co_hz = ppm2hz(co_ppm - carrier_ppm, sys['magnet'], '13C')

    # Build all three variants from Table 1
    variants = [
        {'name': 'BADCOP1', 'rf_hz': 5.94e3, 'cb_inv_ppm': [5, 37], 'cb_prs': False},
        {'name': 'BADCOP2', 'rf_hz': 4.87e3, 'cb_inv_ppm': [28, 35], 'cb_prs': True},
        {'name': 'BADCOP3', 'rf_hz': 7.22e3, 'cb_inv_ppm': [10, 45], 'cb_prs': True},
    ]

    # Design and evaluate each variant
    for k in range(len(variants)):
        # Build the C-beta inversion grid
        cb_inv_ppm = np.linspace(variants[k]['cb_inv_ppm'][0], variants[k]['cb_inv_ppm'][1], 60)
        cb_inv_hz = ppm2hz(cb_inv_ppm - carrier_ppm, sys['magnet'], '13C')

        # Only BADCOP2 and BADCOP3 preserve C-beta outside that band
        if variants[k]['cb_prs']:
            cb_prs_ppm = np.linspace(5, 80, 80)
            mask = (cb_prs_ppm < variants[k]['cb_inv_ppm'][0]) | (cb_prs_ppm > variants[k]['cb_inv_ppm'][1])
            cb_prs_hz = ppm2hz(cb_prs_ppm[mask] - carrier_ppm, sys['magnet'], '13C')
        else:
            # DIV: 979fa0c621a1b9f82a30b3
            cb_prs_hz = np.zeros(0)

        # Assemble full offset list
        all_hz = np.concatenate([ca_hz, co_hz, cb_inv_hz, cb_prs_hz])

        # Build correlated state-to-state targets
        rho_init = [None] * all_hz.size
        rho_targ = [None] * all_hz.size
        for n in range(ca_hz.size):
            # DIV: 09391fabe667de6b58a9b8
            if n % 2 == 0:
                rho_init[n] = Ix
            else:
                rho_init[n] = Iy
            rho_targ[n] = step(spin_system, 2 * np.pi * ca_hz[n] * Lz, rho_init[n], alpha_scale * pulse_dur)
        for n in range(co_hz.size):
            idx = ca_hz.size + n
            rho_init[idx] = Iz
            rho_targ[idx] = -Iz
        for n in range(cb_inv_hz.size):
            idx = ca_hz.size + co_hz.size + n
            rho_init[idx] = Iz
            rho_targ[idx] = -Iz
        for n in range(cb_prs_hz.size):
            idx = ca_hz.size + co_hz.size + cb_inv_hz.size + n
            rho_init[idx] = Iz
            rho_targ[idx] = Iz

        # Set up optimal control problem
        control = {}
        control['isotopes'] = ['13C']
        control['channels'] = [1, 1]
        control['drifts'] = [[D]]
        control['operators'] = [Lx, Ly]
        control['rho_init'] = rho_init
        control['rho_targ'] = rho_targ
        control['pwr_levels'] = 2 * np.pi * variants[k]['rf_hz']
        control['pulse_dt'] = (pulse_dur / 200) * np.ones(200)
        control['offsets'] = [all_hz]
        control['off_ops'] = [Lz]
        control['method'] = 'lbfgs'
        control['max_iter'] = 200
        control['ens_corrs'] = ['rho_ens']
        control['plotting'] = []

        # Enable Bloch-Siegert corrections
        control['bsiegert'] = True

        # Spinach housekeeping
        # DIV: 3fba2ed72e855775871bae
        ss_bs = optimcon(deepcopy(spin_system), control)

        # Optimise the Bloch-Siegert waveform
        guess = np.random.randn(2, len(control['pulse_dt'])) / 8
        pulse_bs, _ = fmaxnewton(ss_bs, grape_xy, guess)
        pulse_bs = control['pwr_levels'] * pulse_bs
        pulse_bs = [pulse_bs[m, :] for m in range(2)]

        # Disable Bloch-Siegert corrections
        control['bsiegert'] = False

        # Spinach housekeeping
        # DIV: 3fc8f6d3dc40582b931e70
        ss_nobs = optimcon(deepcopy(spin_system), control)

        # Optimise the no Bloch-Siegert waveform
        pulse_nobs, _ = fmaxnewton(ss_nobs, grape_xy, guess)
        pulse_nobs = control['pwr_levels'] * pulse_nobs
        pulse_nobs = [pulse_nobs[m, :] for m in range(2)]

        # Validate on a dense ppm grid
        eval_ppm = np.linspace(0, 200, 251)
        eval_hz = ppm2hz(eval_ppm - carrier_ppm, sys['magnet'], '13C')
        mz_bs = np.zeros(eval_hz.shape)
        mz_nobs = np.zeros(eval_hz.shape)
        for n in range(eval_hz.size):
            # Add the offset term
            Hn = D + 2 * np.pi * eval_hz[n] * Lz

            # Add Bloch-siegert virtual control channels to adapted pulse
            # KEEP: 7ad65900d10bb574761fed
            controls_aug, pulse_aug = bloch_siegert(ss_bs, [Lx, Ly], pulse_bs)

            # Run with the Bloch-Siegert physics present
            rho, _, _ = shaped_pulse_xy(ss_bs, Hn, controls_aug, pulse_aug, control['pulse_dt'], Iz, 'expv-pwc')

            # Get the fidelity
            # DIV: 18def4cfefb3bd5faf6b46
            mz_bs[n] = np.real((Iz.conj().T @ rho)[0, 0])

            # Add Bloch-siegert virtual control channels to unadapted pulse
            controls_aug, pulse_aug = bloch_siegert(ss_bs, [Lx, Ly], pulse_nobs)

            # Run with the Bloch-Siegert physics present
            rho, _, _ = shaped_pulse_xy(ss_bs, Hn, controls_aug, pulse_aug, control['pulse_dt'], Iz, 'expv-pwc')

            # Get the fidelity
            # DIV: 609e8d7f0537209c8cf2ab
            mz_nobs[n] = np.real((Iz.conj().T @ rho)[0, 0])

        # Plot the inversion profile
        kfigure()
        plt.plot(eval_ppm, mz_bs, linewidth=1.5)
        plt.plot(eval_ppm, mz_nobs, linewidth=1.5)
        kgrid()
        plt.axvline(x=variants[k]['cb_inv_ppm'][0], color='k', linestyle='--', linewidth=1.0)
        plt.axvline(x=variants[k]['cb_inv_ppm'][1], color='k', linestyle='--', linewidth=1.0)
        kxlabel('$^{13}$C chemical shift / ppm')
        kylabel('Final M$_Z$')
        ktitle(variants[k]['name'] + ' profile')
        klegend(['BSS on', 'BSS off'], loc='best')
        # DIV: 7aa3c926968330f4f0ad33
        plt.gca().invert_xaxis()
        plt.draw()

    # DIV: b0cc808092f9eb6c7a7e76
    plt.show()


if __name__ == '__main__':
    coote_badcop()
