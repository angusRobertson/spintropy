"""
A spin-locking experiment on a two-spin system.

Translated from spin_lock.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import assume, basis, create, evolution, hamiltonian, kfigure, operator, spinach_capture, state, step

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def spin_lock():
    """Spin-locking experiment on a two-spin system."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H', '1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.0, 1.5]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 7.0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial state
    rho = 4 * state(spin_system, 'Lz', 'all')

    # Observable states
    coil_x1 = state(spin_system, ['Lx'], [0])
    coil_x2 = state(spin_system, ['Lx'], [1])
    coil_y1 = state(spin_system, ['Ly'], [0])
    coil_y2 = state(spin_system, ['Ly'], [1])
    coil_z1 = state(spin_system, ['Lz'], [0])
    coil_z2 = state(spin_system, ['Lz'], [1])

    # Pulse operators
    Lx = operator(spin_system, 'Lx', 'all')
    Ly = operator(spin_system, 'Ly', 'all')

    # Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Spin-locking field of 1.5 kHz along Y
    H = H + 2 * np.pi * 1.5e3 * Ly

    # Initial 90-degree pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Time evolution
    coils = np.column_stack(
        [
            coil_x1.toarray(),
            coil_y1.toarray(),
            coil_z1.toarray(),
            coil_x2.toarray(),
            coil_y2.toarray(),
            coil_z2.toarray(),
        ]
    )
    answer = evolution(spin_system, H, coils, rho, 1e-4, 100, 'multichannel')

    # Bloch sphere plot
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')

    # Draw sphere
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    X = np.outer(np.cos(u), np.sin(v))
    Y = np.outer(np.sin(u), np.sin(v))
    Z = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(X, Y, Z, alpha=0.5, edgecolor='gray', linewidth=0.1, cmap='bone')

    # Plot the trajectories above the translucent sphere
    answer = np.real(answer).T
    ax.plot(answer[:, 0], answer[:, 1], answer[:, 2], 'b-', zorder=10)
    ax.plot(answer[:, 3], answer[:, 4], answer[:, 5], 'r-', zorder=10)
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_box_aspect([1, 1, 1])

    # The default three-dimensional view, seen orthographically
    ax.view_init(elev=30, azim=-127.5)
    ax.set_proj_type('ortho')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    spin_lock()
