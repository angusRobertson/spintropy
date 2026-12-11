"""
A demonstration that the JDNP effect vanishes when the second electron
is removed from the system. Proton polarisation as a function of time
for specific external fields is plotted. See also the "bot row" simula-
tion where both electrons are active and the JDNP enhancement is pre-
sent. Further details in:

              https://doi.org/10.1039/d1cp04186j

Translated from fig_3_time_dep_top_row.m

Calculation time: seconds, line-by-line plotting

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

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
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    operator,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification


@add_citation('Concilio2022', 'J-driven DNP in solution')
def fig_3_time_dep_top_row():
    """JDNP vanishes with one electron removed (top row of Figure 3)."""

    # Load the spin system
    sys, inter, bas, parameters = system_specification()

    # Kill the second electron (keep spins 0 and 1 only)
    sys['isotopes'] = [sys['isotopes'][0], sys['isotopes'][1]]
    inter['zeeman']['matrix'] = [inter['zeeman']['matrix'][0], inter['zeeman']['matrix'][1]]
    inter['coordinates'] = [inter['coordinates'][0], inter['coordinates'][1]]
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}

    # Remove SRFK-specific fields and switch to Redfield only
    del inter['srfk_tau_c']
    del inter['srfk_mdepth']
    inter['relaxation'] = ['redfield']

    # Experiment parameters
    parameters['mw_pwr'] = 2 * np.pi * 250e3
    parameters['t_step'] = 1e-3
    parameters['nsteps'] = 300

    # Magnetic field grid, Tesla
    field_grid = [0.034, 0.34, 3.4]

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.75, 0.5]))

    # Loop over the fields
    for n in range(len(field_grid)):
        # Set magnet field
        sys['magnet'] = field_grid[n]

        # Set microwave offset frequency
        f_free = g2freq(parameters['g_ref'], sys['magnet'])
        f_trityl = g2freq(parameters['g_trityl'], sys['magnet'])
        parameters['mw_off'] = 2 * np.pi * (f_trityl - f_free)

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
        ax = plt.subplot(1, 3, n + 1)
        ax.plot(t_axis, answer)
        kgrid(ax=ax)
        ktitle('$B_0$ = ' + num2str(field_grid[n]) + ' Tesla', ax=ax)
        kylabel(r'$^{1}$H DNP', ax=ax)
        kxlabel('time / seconds', ax=ax)

    plt.show()

    spinach_capture(t_axis=t_axis, answer=answer)


if __name__ == '__main__':
    fig_3_time_dep_top_row()
