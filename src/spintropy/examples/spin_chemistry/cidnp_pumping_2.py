"""
A simulation of Figure 2A in IK's paper on chemically amplified
NOEs (https://doi.org/10.1016/j.jmr.2004.01.011).

Translated from cidnp_pumping_2.m

Calculation time: seconds.

MATLAB implementation author(s):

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
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    magpump,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
    unit_state,
)


@add_citation('Kuprov2004', 'Chemically amplified 19F-1H NOE')
def cidnp_pumping_2():
    """Figure 2A from IK's chemically amplified NOE paper."""

    # Magnet field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['1H', '19F']

    # Chemical shifts
    inter = {'zeeman': {'scalar': [0.0, 0.0]}}

    # Chemical shift anisotropies (DFT)
    inter['zeeman']['eigs'] = [[0, 0, 0], [-47, -16, 63]]
    inter['zeeman']['euler'] = [[0, 0, 0], [0, 0, 0]]

    # Coordinates (DFT)
    inter['coordinates'] = [[0, 0, 0], [0, 2.60, 0]]

    # J-coupling (expt)
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 50

    # Relaxation theories
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [110e-12]
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Get relaxation matrix
    R = relaxation(spin_system)

    # Get detection states
    Hz = state(spin_system, ['Lz'], [0])
    Fz = state(spin_system, ['Lz'], [1])
    HzFz = state(spin_system, ['Lz', 'Lz'], [0, 1])

    # Build the coil as a multi-column matrix
    if sps.issparse(Fz):
        coil = sps.hstack([Fz, -HzFz, Hz], format='csc')
    else:
        coil = np.column_stack([Fz, -HzFz, Hz])

    # Add pumping terms
    R = magpump(spin_system, R, 2 * Hz, 1.3)
    R = magpump(spin_system, R, 2 * Fz, 34.0)

    # Proton also has other relaxation
    R = R - 3.0 * (Hz @ Hz.conj().T)

    # Start at equilibrium
    rho0 = unit_state(spin_system) + 2 * Hz + 2 * Fz

    # Run the evolution
    answer = evolution(spin_system, H + 1j * R, coil, rho0, 0.1, 40, 'multichannel')

    # Do the plotting
    kfigure()
    scale_figure(np.array([1.5, 1.0]))
    time_axis = np.linspace(0, 4, 41)

    # Fluorine magnetisation
    ax = plt.subplot(1, 3, 1)
    ax.plot(time_axis, np.real(answer[0, :]))
    ktitle(r'$F_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    kgrid(ax)

    # Longitudinal two-spin order
    ax = plt.subplot(1, 3, 2)
    ax.plot(time_axis, np.real(answer[1, :]))
    ktitle(r'$-H_{\mathrm{Z}}F_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    kgrid(ax)

    # Proton magnetisation
    ax = plt.subplot(1, 3, 3)
    ax.plot(time_axis, np.real(answer[2, :]))
    ktitle(r'$H_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    kgrid(ax)

    plt.show()

    spinach_capture(time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    cidnp_pumping_2()
