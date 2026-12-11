"""
A model of the CIDNP magnetisation pumping process described in
IK's paper:

          https://doi.org/10.1016/j.jmr.2004.01.011

The system is pumped for 0.5 seconds, and then allowed to relax.

Calculation time: seconds.

Miguel Mompean

Translated from cidnp_flash_acquire.m

MATLAB implementation author(s):

    Ilya Kuprov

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
def cidnp_flash_acquire():
    """CIDNP magnetisation pumping process simulation."""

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
    inter['coordinates'] = [[0.00, 0.00, 0.00], [0.00, 2.60, 0.00]]

    # J-coupling (expt)
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 50

    # Relaxation theories
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [110e-12]
    inter['equilibrium'] = 'zero'

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the relevant states
    Hz = state(spin_system, ['Lz'], [0])
    Fz = state(spin_system, ['Lz'], [1])
    HzFz = state(spin_system, ['Lz', 'Lz'], [0, 1])
    Hz = Hz / np.linalg.norm(Hz.toarray(), 2)
    Fz = Fz / np.linalg.norm(Fz.toarray(), 2)
    HzFz = HzFz / np.linalg.norm(HzFz.toarray(), 2)

    # Get the Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Get relaxation matrix
    R = relaxation(spin_system)

    # Thermalise R to Hz+Fz
    if not sps.issparse(R):
        R = sps.csc_matrix(R)
    R = R.tolil()
    R[0, 0] = 1
    target = Hz + Fz
    if sps.issparse(target):
        target = target.toarray().ravel()
    else:
        target = np.asarray(target).ravel()
    R_dense_col = -(R @ target.reshape(-1, 1))
    R[:, 0] = R_dense_col
    R = R.tocsc()

    # Add pumping terms
    R_light = magpump(spin_system, R, Hz, 1.3)
    R_light = magpump(spin_system, R_light, Fz, 34.0)

    # Start at equilibrium
    rho0 = unit_state(spin_system) + Hz + Fz

    # Run the evolution with illumination, 50 steps of 0.01 seconds
    traj_a = evolution(spin_system, H + 1j * R_light, [], rho0, 0.01, 50, 'trajectory')

    # Run the evolution without illumination, 500 steps of 0.01 seconds
    traj_b = evolution(spin_system, H + 1j * R, [], traj_a[:, -1], 0.01, 500, 'trajectory')

    # Concatenate trajectories
    traj = np.hstack([traj_a, traj_b[:, 1:]])

    # Get the time axis
    x_axis = np.linspace(0, 5.5, 551)

    # Do the plotting
    kfigure()
    scale_figure(np.array([1.5, 1.0]))

    # Fluorine magnetisation
    ax = plt.subplot(1, 3, 1)
    ax.plot(x_axis, np.real(Fz.conj().T @ traj).ravel())
    kgrid(ax)
    ktitle(r'$F_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    ax.set_ylim([0, 15])

    # Proton magnetisation
    ax = plt.subplot(1, 3, 2)
    ax.plot(x_axis, np.real(Hz.conj().T @ traj).ravel())
    kgrid(ax)
    ktitle(r'$H_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    ax.set_ylim([0, 1.5])

    # Longitudinal two-spin order
    ax = plt.subplot(1, 3, 3)
    ax.plot(x_axis, np.real(-2 * HzFz.conj().T @ traj).ravel())
    kgrid(ax)
    ktitle(r'$H_{\mathrm{Z}}F_{\mathrm{Z}}$', ax=ax)
    kxlabel('time, s', ax=ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    ax.set_ylim([-1.0, 0])

    plt.show()

    spinach_capture(x_axis=x_axis, traj=traj, Fz=Fz, Hz=Hz, HzFz=HzFz)


if __name__ == '__main__':
    cidnp_flash_acquire()
