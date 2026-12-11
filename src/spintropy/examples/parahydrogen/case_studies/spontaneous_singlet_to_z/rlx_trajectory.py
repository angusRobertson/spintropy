"""
Time dependence of LzSz and Lz+Sz spin orders in a parahydrogen
molecule coordinated to a nickel cage that creates large chemical
shift anisotropy. Done for Gloggler group, paper link coming in
due course; see also the Mathematica worksheet.

Translated from rlx_trajectory.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    assume,
    basis,
    create,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    relaxation,
    remtrace,
    scale_figure,
    singlet,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def rlx_trajectory():
    """Singlet-to-Lz conversion trajectory under CSA-driven relaxation."""

    # Magnet field, Tesla
    sys = {}
    sys['magnet'] = 18.7893

    # Isotopes
    sys['isotopes'] = ['1H', '1H']

    # Coordinates (for dipole tensor)
    inter = {}
    inter['coordinates'] = [np.array([0.1399, 16.6491, 21.2341]), np.array([-1.1060, 18.4823, 21.4751])]

    # Zeeman interaction tensors, traces subtracted
    inter['zeeman'] = {
        'matrix': [
            remtrace(
                np.array(
                    [
                        [61.897647, 13.533565, 1.607280],
                        [11.111659, 47.381098, -25.571782],
                        [-2.442233, -20.906587, 28.555729],
                    ]
                )
            ),
            remtrace(
                np.array(
                    [
                        [39.335394, 18.002885, -24.966389],
                        [20.627469, 55.372869, 5.145218],
                        [-20.402191, 0.581529, 43.347552],
                    ]
                )
            ),
        ]
    }

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [500e-12]

    # Formalism and basis
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Build the Liouvillian
    H, _ = hamiltonian(spin_system)
    L = H + 1j * relaxation(spin_system)

    # Initial state
    rho = singlet(spin_system, 0, 1)

    # Detection states
    A = state(spin_system, ['L+', 'L-'], [0, 1]) + state(spin_system, ['L-', 'L+'], [0, 1])
    B = state(spin_system, ['Lz', 'Lz'], [0, 1])
    C = state(spin_system, 'Lz', 'all')

    # Time evolution - use scipy.sparse.hstack for sparse state vectors;
    # np.column_stack does not handle sparse matrices correctly
    from scipy.sparse import issparse, hstack as sp_hstack

    coil_list = [A / 2, 4 * B, C]
    if any(issparse(c) for c in coil_list):
        coils = sp_hstack(coil_list, format='csc')
    else:
        coils = np.column_stack(coil_list)
    traj = evolution(spin_system, L, coils, rho, 2e-3, 1000, 'multichannel')

    # Plotting
    time_axis = np.linspace(0, 2, 1001)
    kfigure()
    plt.plot(time_axis, np.real(traj).T)
    kxlabel('time, seconds')
    kgrid()
    kylabel('observable')
    plt.gca().set_xmargin(0.0)
    klegend(
        [
            r'$\mathbf{L}_{+}\mathbf{S}_{-}+\mathbf{L}_{-}\mathbf{S}_{+}$',
            r'$\mathbf{L}_{\mathrm{z}}\mathbf{S}_{\mathrm{z}}$',
            r'$\mathbf{L}_{\mathrm{z}}+\mathbf{S}_{\mathrm{z}}$',
        ],
        loc='best',
        fontsize=14,
    )
    scale_figure(np.array([1.0, 0.75]))
    plt.show()

    spinach_capture(time_axis=time_axis, traj=traj)


if __name__ == '__main__':
    rlx_trajectory()
