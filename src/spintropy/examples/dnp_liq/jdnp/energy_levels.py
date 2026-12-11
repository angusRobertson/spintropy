"""
Energy level diagram transition from the Zeeman limit to
the exchange coupling limit in a two-electron system.

Translated from energy_levels.m

MATLAB implementation author(s):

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
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    spin,
    spinach_capture,
)


def energy_levels():
    """Energy level diagram from Zeeman to exchange coupling limit."""

    # 600 MHz magnet
    sys = {}
    sys['magnet'] = 14.1

    # Two electrons
    sys['isotopes'] = ['E', 'E']

    # Exaggerate g-factor difference
    inter = {}
    inter['zeeman'] = {'scalar': [1.9, 2.1]}

    # Hilbert space calculation
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relevant operators
    Hz, _ = hamiltonian(assume(spin_system, 'labframe'))
    Lj = (
        operator(spin_system, ['Lx', 'Lx'], [0, 1])
        + operator(spin_system, ['Ly', 'Ly'], [0, 1])
        + operator(spin_system, ['Lz', 'Lz'], [0, 1])
    )

    # omega_j scan from 0 to omega_e
    _, gamma_e, _ = spin('E')
    omega_e = sys['magnet'] * gamma_e
    omega_j = np.linspace(-3 * omega_e, 3 * omega_e, 1000)

    # Get the energy levels
    energies = np.zeros((4, len(omega_j)))
    for n in range(len(omega_j)):
        # Diagonalise the Hamiltonian
        H_total = Hz - omega_j[n] * Lj
        H_dense = H_total.toarray() if hasattr(H_total, 'toarray') else np.asarray(H_total)
        D = np.linalg.eigvalsh(H_dense)

        # Sort and record energies
        energies[:, n] = np.sort(D)

    # Plot energies
    kfigure()
    for k in range(energies.shape[0]):
        plt.plot(omega_j / omega_e, energies[k, :] / omega_e, 'k-')
    kxlabel(r'$\omega_{J}/\omega_{E}$')
    kylabel(r'$\omega/\omega_{E}$')
    kgrid()
    plt.show()

    spinach_capture(omega_j=omega_j, omega_e=omega_e, energies=energies)


if __name__ == '__main__':
    energy_levels()
