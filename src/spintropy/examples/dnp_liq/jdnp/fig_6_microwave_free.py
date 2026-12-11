"""
A demonstration of Maria Grazia Concilio's microwave-free JDNP effect
where a field ramp in combination with unequal relaxation rates of
singlet-alpha and singlet-beta product states creates nuclear magneti-
sation enhancement beyond the Boltzmann level at both the starting and
the final field.

Translated from fig_6_microwave_free.m

Calculation time: minutes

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
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    relaxation,
    scale_figure,
    spin,
    spinach_capture,
    state,
    unit_state,
)
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification


def fig_6_microwave_free():
    """Microwave-free JDNP via field ramp."""

    # Load the spin system
    sys, inter, bas = system_specification()[:3]

    # Magnet fields
    start_field = 14.09
    match_field = 11.74
    final_field = 9.39

    # Match exchange coupling to the midpoint field
    _, gamma_E, _ = spin('E')
    _, gamma_1H, _ = spin('1H')
    inter['coupling']['scalar'][1][2] = match_field * (gamma_E + gamma_1H) / (2 * np.pi)

    # Increase viscosity
    inter['tau_c'] = [2.2e-9]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Get thermal equilibrium at starting field
    sys['magnet'] = start_field
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'labframe')
    H0, _ = hamiltonian(spin_system, 'left')
    rho_eq = equilibrium(spin_system, H0)

    # Set up a field ramp and time step
    field_grid = np.linspace(start_field, final_field, 211)
    dt = 1e-4

    # Preallocate the trajectory
    n_states = rho_eq.shape[0]
    traj = np.zeros((n_states, len(field_grid) + 1), dtype=complex)

    # Set starting point
    rho_eq_dense = rho_eq.toarray() if hasattr(rho_eq, 'toarray') else np.asarray(rho_eq)
    traj[:, 0] = rho_eq_dense.flatten()

    # Run through the field ramp
    for n in range(len(field_grid)):
        # Set the magnetic field
        sys['magnet'] = field_grid[n]

        # Run the housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Get the generators
        H, _ = hamiltonian(assume(spin_system, 'labframe'))
        R = relaxation(spin_system)

        # Run the time evolution
        rho_n = traj[:, n].reshape(-1, 1)
        rho_next = evolution(spin_system, H + 1j * R, [], rho_n, dt, 1, 'final')
        rho_next_dense = rho_next.toarray() if hasattr(rho_next, 'toarray') else np.asarray(rho_next)
        traj[:, n + 1] = rho_next_dense.flatten()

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
    def _densify(M):
        """Convert to dense array if sparse, otherwise ensure ndarray."""
        return M.toarray() if hasattr(M, 'toarray') else np.asarray(M)

    coils = np.column_stack(
        [
            _densify(Tpa),
            _densify(Tpb),
            _densify(Tma),
            _densify(Tmb),
            _densify(T0a),
            _densify(T0b),
            _densify(Sa),
            _densify(Sb),
            _densify(SNz),
            _densify(TpNz),
            _densify(T0Nz),
            _densify(TmNz),
            _densify(E1z),
            _densify(E2z),
            _densify(Nz),
        ]
    )

    # Compute the observables
    answer = np.real(coils.conj().T @ traj)

    # Plotting
    kfigure()
    ax1 = plt.subplot(1, 3, 1)
    scale_figure(np.array([1.75, 0.5]))
    time_axis = np.linspace(0, len(field_grid) * dt, len(field_grid) + 1)

    # Panel 1: triplet alpha and beta populations
    ax1.plot(time_axis, answer[0, :], 'b-')
    ax1.plot(time_axis, answer[2, :], 'b-')
    ax1.plot(time_axis, answer[4, :], 'b-')
    ax1.plot(time_axis, answer[1, :], 'r-')
    ax1.plot(time_axis, answer[3, :], 'r-')
    ax1.plot(time_axis, answer[5, :], 'r-')
    kgrid(ax=ax1)
    ax1.set_xlabel('time / seconds')
    ax1.set_ylabel('state population')
    ax1.legend(
        [
            r'${T_{+,\alpha}}$',
            r'${T_{-,\alpha}}$',
            r'${T_{0,\alpha}}$',
            r'${T_{+,\beta}}$',
            r'${T_{-,\beta}}$',
            r'${T_{0,\beta}}$',
        ],
        loc='best',
    )
    ax1.set_xlim([time_axis[0], time_axis[-1]])

    # Fit the vertical limits to the data range
    ax1.set_ymargin(0.0)

    # Panel 2: singlet alpha and beta populations
    ax2 = plt.subplot(1, 3, 2)
    ax2.plot(time_axis, answer[6, :], 'b-')
    ax2.plot(time_axis, answer[7, :], 'r-')
    kgrid(ax=ax2)
    ax2.set_xlabel('time / seconds')
    ax2.set_ylabel('state population')
    ax2.legend([r'${S_{\alpha}}$', r'${S_{\beta}}$'], loc='best')
    ax2.set_xlim([time_axis[0], time_axis[-1]])

    # Fit the vertical limits to the data range
    ax2.set_ymargin(0.0)

    # Panel 3: nuclear Lz
    ax3 = plt.subplot(1, 3, 3)
    ax3.plot(time_axis, answer[14, :], 'b-')
    ax3.set_xlabel('time / seconds')
    ax3.set_ylabel('state population')
    ax3.legend([r'${N_{\rm{Z}}}$'], loc='best')
    kgrid(ax=ax3)
    ax3.set_xlim([time_axis[0], time_axis[-1]])

    # Fit the vertical limits to the data range
    ax3.set_ymargin(0.0)

    plt.show()

    spinach_capture(time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    fig_6_microwave_free()
