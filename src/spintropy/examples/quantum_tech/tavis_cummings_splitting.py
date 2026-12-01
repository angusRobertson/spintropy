"""
Collective normal-mode splitting in the Tavis-Cummings model
for one to four identical electron spins coupled to a common
microwave cavity mode. The bright-state splitting follows the
square-root scaling of Tavis and Cummings, Phys. Rev. 170,
379 (1968).

Translated from tavis_cummings_splitting.m

Calculation time: seconds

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
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    spinach_capture,
    state,
)


@add_citation('Tavis1968', 'Square-root scaling of collective splitting')
def tavis_cummings_splitting():
    """Collective normal-mode splitting in the Tavis-Cummings model."""

    # Coupling strength
    # KEEP: 2555a08bd60f267fd76d04
    coupling = 3e6

    # Preallocate the splitting array
    spin_counts = np.arange(1, 5)
    splitting = np.zeros(spin_counts.shape)

    # Loop over ensemble sizes
    for n in spin_counts:
        # Magnet field
        sys = {'magnet': 0}

        # Particle specification
        sys['isotopes'] = ['E'] * n + ['C3']

        # Resonant cavity coupled to every spin
        # KEEP: e20a1b786949a19f4328f5
        # DIV: 38cecfad9320964171bb81
        inter = {'modes': {'frqs': [None] * n + [0]}}
        inter['modes']['exchange'] = [[None] * (n + 1) for _ in range(n + 1)]
        for k in range(n):
            inter['modes']['exchange'][k][n] = coupling

        # Formalism and basis
        bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Tavis-Cummings Hamiltonian from the declared couplings
        # DIV: 2eeaa834dc3321906cf28a
        spin_system = assume(spin_system, 'cavity')
        H, _ = hamiltonian(spin_system)
        H = (H + H.conj().T) / 2

        # Locate the one-excitation manifold
        one_quant = sps.eye(H.shape[0], format='csc')
        subspace = np.zeros(n + 1, dtype=int)
        for k in range(n):
            spin_state = ['ZL1'] * n
            spin_state[k] = 'ZL2'
            projector = state(spin_system, spin_state + ['BL1'], list(range(n + 1)))

            # DIV: 06243b47cf065f97551214
            subspace[k] = np.nonzero(np.real(projector.diagonal()) > 0.5)[0].item()
        projector = state(spin_system, ['ZL1'] * n + ['BL2'], list(range(n + 1)))
        subspace[n] = np.nonzero(np.real(projector.diagonal()) > 0.5)[0].item()
        one_quant = one_quant[:, subspace]

        # Extract the bright-mode splitting
        energies = np.sort(np.real(np.linalg.eigvals((one_quant.conj().T @ H @ one_quant).toarray())))
        splitting[n - 1] = np.max(energies) - np.min(energies)

    # Compute the analytical splitting
    analytical = 2 * np.sqrt(spin_counts) * 2 * np.pi * coupling

    # Validate the square-root scaling
    if np.max(np.abs(splitting - analytical) / analytical) > 1e-10:
        raise RuntimeError('Tavis-Cummings splitting does not follow square-root scaling.')

    # Plot numerical and analytical splittings
    # DIV: d68b69fb4c68eac5dd1cfe
    kfigure()
    plt.plot(spin_counts, splitting / (2 * np.pi * 1e6), 'ko', markerfacecolor='k', clip_on=False)
    plt.plot(spin_counts, analytical / (2 * np.pi * 1e6), 'r-', linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('number of spins')
    kylabel('bright-mode splitting, MHz')
    ktitle('Tavis-Cummings square-root scaling')
    klegend(['numerical', 'analytical'], loc='best')
    plt.show()

    spinach_capture(spin_counts=spin_counts, splitting=splitting, analytical=analytical)


if __name__ == '__main__':
    tavis_cummings_splitting()
