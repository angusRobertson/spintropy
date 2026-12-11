"""
Time evolution of the individual states in the basis set built from the
singlet-triplet basis on the two electrons and Cartesian spin operator
basis on the nucleus, demonstrating the imbalance between singlet-alpha
and singlet-beta subspace. This leads to transient nuclear spin polari-
sation. Details in:

              https://doi.org/10.1039/d1cp04186j

Translated from fig_4_state_amplitudes.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    g2freq,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    relaxation,
    scale_figure,
    spin,
    spinach_capture,
    state,
    unit_state,
)
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification


@add_citation('Concilio2022', 'J-driven DNP in solution')
def fig_4_state_amplitudes():
    """JDNP singlet-triplet state amplitude evolution."""

    # Load the spin system
    sys, inter, bas, parameters = system_specification()

    # Experiment parameters
    parameters['mw_pwr'] = 2 * np.pi * 250e3
    parameters['t_step'] = 1e-3
    parameters['nsteps'] = 700

    # Set the magnet
    sys['magnet'] = 14.08

    # Set microwave offset frequency
    f_free = g2freq(parameters['g_ref'], sys['magnet'])
    f_trityl = g2freq(parameters['g_trityl'], sys['magnet'])
    parameters['mw_off'] = 2 * np.pi * (f_trityl - f_free)

    # Set the exchange coupling
    electron_zeeman_tensor = g2freq(inter['zeeman']['matrix'][1], sys['magnet'])
    electron_zeeman_iso = np.mean(np.diag(electron_zeeman_tensor))
    _, gamma_1H, _ = spin('1H')
    proton_zeeman_iso = sys['magnet'] * gamma_1H / (2 * np.pi)
    inter['coupling']['scalar'][1][2] = electron_zeeman_iso + proton_zeeman_iso

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Electron operators
    Ex = operator(spin_system, 'Lx', 'E')
    Ez = operator(spin_system, 'Lz', 'E')

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Hamiltonian and relaxation superoperator
    H, _ = hamiltonian(assume(spin_system, 'esr'))
    R = relaxation(spin_system)

    # Add microwave terms to the Hamiltonian
    H = H + parameters['mw_pwr'] * Ex + parameters['mw_off'] * Ez

    # Build component operators
    unit = unit_state(spin_system)
    Nz = state(spin_system, ['Lz'], [0])
    E1z = state(spin_system, ['Lz'], [1])
    E2z = state(spin_system, ['Lz'], [2])
    NzE1z = state(spin_system, ['Lz', 'Lz'], [0, 1])
    NzE2z = state(spin_system, ['Lz', 'Lz'], [0, 2])
    LzE2z = state(spin_system, ['Lz', 'Lz'], [1, 2])
    E1mE2p = state(spin_system, ['L-', 'L+'], [1, 2])
    E1pE2m = state(spin_system, ['L+', 'L-'], [1, 2])
    NzE1zE2z = state(spin_system, ['Lz', 'Lz', 'Lz'], [0, 1, 2])
    NzE1mE2p = state(spin_system, ['Lz', 'L-', 'L+'], [0, 1, 2])
    NzE1pE2m = state(spin_system, ['Lz', 'L+', 'L-'], [0, 1, 2])

    # Build alpha singlet and triplet states
    Sa = unit / 8 + Nz / 4 - E1mE2p / 4 - E1pE2m / 4 - LzE2z / 2 - NzE1mE2p / 2 - NzE1pE2m / 2 - NzE1zE2z
    Tpa = unit / 8 + Nz / 4 + E1z / 4 + E2z / 4 + LzE2z / 2 + NzE2z / 2 + NzE1z / 2 + NzE1zE2z
    T0a = unit / 8 + Nz / 4 + E1mE2p / 4 + E1pE2m / 4 - LzE2z / 2 + NzE1mE2p / 2 + NzE1pE2m / 2 - NzE1zE2z
    Tma = unit / 8 + Nz / 4 - E1z / 4 - E2z / 4 + LzE2z / 2 - NzE2z / 2 - NzE1z / 2 + NzE1zE2z

    # Build beta singlet and triplet states
    Sb = unit / 8 - Nz / 4 - E1mE2p / 4 - E1pE2m / 4 - LzE2z / 2 + NzE1mE2p / 2 + NzE1pE2m / 2 + NzE1zE2z
    Tpb = unit / 8 - Nz / 4 + E1z / 4 + E2z / 4 + LzE2z / 2 - NzE2z / 2 - NzE1z / 2 - NzE1zE2z
    T0b = unit / 8 - Nz / 4 + E1mE2p / 4 + E1pE2m / 4 - LzE2z / 2 - NzE1mE2p / 2 - NzE1pE2m / 2 + NzE1zE2z
    Tmb = unit / 8 - Nz / 4 - E1z / 4 - E2z / 4 + LzE2z / 2 + NzE2z / 2 + NzE1z / 2 - NzE1zE2z

    # Build Nz-singlet and Nz-triplet states
    SNz = Nz / 4 - NzE1mE2p / 2 - NzE1pE2m / 2 - NzE1zE2z
    TpNz = Nz / 4 + NzE1z / 2 + NzE2z / 2 + NzE1zE2z
    T0Nz = Nz / 4 + NzE1mE2p / 2 + NzE1pE2m / 2 - NzE1zE2z
    TmNz = Nz / 4 - NzE1z / 2 - NzE2z / 2 + NzE1zE2z

    # Detection states
    coils = np.column_stack(
        [
            Tpa.toarray(),
            Tpb.toarray(),
            Tma.toarray(),
            Tmb.toarray(),
            T0a.toarray(),
            T0b.toarray(),
            Sa.toarray(),
            Sb.toarray(),
            SNz.toarray(),
            TpNz.toarray(),
            T0Nz.toarray(),
            TmNz.toarray(),
            E1z.toarray(),
            E2z.toarray(),
            Nz.toarray(),
        ]
    )

    # Run the time evolution
    answer = evolution(
        spin_system, H + 1j * R, coils, rho_eq, parameters['t_step'], parameters['nsteps'], 'multichannel'
    )

    # Time axis generation
    t_axis = np.linspace(0, parameters['t_step'] * parameters['nsteps'], parameters['nsteps'] + 1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.75, 0.5]))

    # Panel 1: triplet alpha and beta populations
    ax1 = plt.subplot(1, 3, 1)
    ax1.plot(t_axis[1:], np.real(answer[0, 1:]), 'b-')
    ax1.plot(t_axis[1:], np.real(answer[2, 1:]), 'b-')
    ax1.plot(t_axis[1:], np.real(answer[4, 1:]), 'b-')
    ax1.plot(t_axis[1:], np.real(answer[1, 1:]), 'r-')
    ax1.plot(t_axis[1:], np.real(answer[3, 1:]), 'r-')
    ax1.plot(t_axis[1:], np.real(answer[5, 1:]), 'r-')
    kxlabel('time / seconds', ax=ax1)
    kylabel('state population', ax=ax1)
    klegend(
        [
            r'${T_{+,\alpha}}$',
            r'${T_{-,\alpha}}$',
            r'${T_{0,\alpha}}$',
            r'${T_{+,\beta}}$',
            r'${T_{-,\beta}}$',
            r'${T_{0,\beta}}$',
        ],
        ax=ax1,
        loc='best',
    )
    kgrid(ax=ax1)
    ax1.set_xlim([t_axis[1], t_axis[-1]])

    # Pad the vertical limits by 7% of the data range
    ax1.set_ymargin(0.07)

    # Panel 2: singlet alpha and beta populations
    ax2 = plt.subplot(1, 3, 2)
    ax2.plot(t_axis[1:], np.real(answer[6, 1:]), 'b-')
    ax2.plot(t_axis[1:], np.real(answer[7, 1:]), 'r-')
    kgrid(ax=ax2)
    kxlabel('time / seconds', ax=ax2)
    kylabel('state population', ax=ax2)
    klegend([r'${S_{\alpha}}$', r'${S_{\beta}}$'], ax=ax2, loc='best')
    ax2.set_xlim([t_axis[1], t_axis[-1]])

    # Pad the vertical limits by 7% of the data range
    ax2.set_ymargin(0.07)

    # Panel 3: nuclear Lz
    ax3 = plt.subplot(1, 3, 3)
    ax3.plot(t_axis[1:], np.real(answer[14, 1:]), 'b-')
    kxlabel('time / seconds', ax=ax3)
    kylabel('state population', ax=ax3)
    klegend([r'${N_{\rm{Z}}}$'], ax=ax3, loc='best')
    kgrid(ax=ax3)
    ax3.set_xlim([t_axis[1], t_axis[-1]])

    # Pad the vertical limits by 7% of the data range
    ax3.set_ymargin(0.07)

    plt.show()

    spinach_capture(t_axis=t_axis, answer=answer)


if __name__ == '__main__':
    fig_4_state_amplitudes()
