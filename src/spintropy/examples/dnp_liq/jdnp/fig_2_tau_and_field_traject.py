"""
Time evolution plot for JDNP: proton polarisation as a function of time
for specific external fields and rotational correlation times. The inter-
electron exchange coupling is set to the matching condition at each field.
Further details in:

              https://doi.org/10.1039/d1cp04186j

Translated from fig_2_tau_and_field_traject.m

Calculation time: seconds, line-by-line plotting

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np
import scipy.sparse as sps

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
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    operator,
    relaxation,
    scale_figure,
    spin,
    spinach_capture,
    state,
)
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification


@add_citation('Concilio2022', 'J-driven DNP in solution')
def fig_2_tau_and_field_traject():
    """JDNP time evolution for different fields and correlation times."""

    # Load the spin system
    sys, inter, bas, parameters = system_specification()

    # Experiment parameters
    parameters['mw_pwr'] = 2 * np.pi * 250e3
    parameters['t_step'] = 1e-3
    parameters['nsteps'] = 200

    # Magnetic field grid, Tesla
    field_grid = [0.5, 3.4, 7.0, 11.7, 14.1, 23.5]

    # Correlation time grid, seconds
    tau_c = [300e-12, 400e-12, 500e-12, 600e-12]

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.75, 1.0]))

    # Loop over the field grid
    for n in range(len(field_grid)):
        # Set magnet field
        sys['magnet'] = field_grid[n]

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

        # Set subplot properties
        ax = plt.subplot(2, 3, n + 1)

        # Loop over correlation times
        for k in range(len(tau_c)):
            # Set correlation time
            locinter = copy.deepcopy(inter)
            locinter['tau_c'] = [tau_c[k]]

            # Enable zero track elimination
            sys['enable'] = ['zte']

            # Spinach housekeeping
            spin_system = create(sys, locinter)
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

            # Detection state: Lz on the proton
            coil = state(spin_system, 'Lz', '1H')

            # Run the time evolution and normalise to thermal equilibrium
            answer = evolution(
                spin_system, H + 1j * R, coil, rho_eq, parameters['t_step'], parameters['nsteps'], 'observable'
            )
            norm_val = coil.conj().T @ rho_eq
            if sps.issparse(norm_val):
                norm_val = norm_val.toarray()
            answer = np.real(answer / np.asarray(norm_val).item())

            # Time axis generation
            t_axis = np.linspace(0, parameters['t_step'] * parameters['nsteps'], parameters['nsteps'] + 1)

            # Plotting
            ax.plot(1e3 * t_axis, answer)

        # Set subplot formatting
        ax.set_xlim([1e3 * t_axis[0], 1e3 * t_axis[-1]])
        ax.set_ylim([-250, 50])
        kgrid(ax=ax)
        ktitle('$B_0$ = ' + num2str(field_grid[n]) + ' Tesla', ax=ax)
        kylabel(r'$^{1}$H DNP', ax=ax)
        kxlabel('time / ms', ax=ax)
        klegend(
            [r'$\tau_c = 300$ ps', r'$\tau_c = 400$ ps', r'$\tau_c = 500$ ps', r'$\tau_c = 600$ ps'], ax=ax, loc='best'
        )

    plt.show()

    spinach_capture(t_axis=t_axis, answer=answer)


if __name__ == '__main__':
    fig_2_tau_and_field_traject()
