"""
Jaynes-Cummings coupling between a spin and an electromagnetic
cavity mode with five population numbers included. The avoided
crossing in the one-photon energy level splitting of the mode
is plotted with respect to the detuning.

Translated from jaynes_cummings_a.m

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
    state,
)


def jaynes_cummings_a():
    """Jaynes-Cummings avoided crossing in the one-photon manifold of a spin-cavity system."""

    # Magnet field
    sys = {'magnet': 0.33}

    # System
    sys['isotopes'] = ['E', 'C5']

    # Cavity resonant with the electron
    # DIV: 40121851e686cbbb3f4224
    _, gamma_e, _ = spin('E')
    e_frq = -sys['magnet'] * gamma_e / (2 * np.pi)
    # DIV: 16ab641367827d8df2163d
    inter = {'modes': {}}
    inter['modes']['frqs'] = [None, e_frq]
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 2.828e6

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Rotating frame Hamiltonian
    # DIV: a932d1c0d378c9045693fa
    spin_system = assume(spin_system, 'cavity')
    H_JC, _ = hamiltonian(spin_system)

    # Electron detuning operator
    Ez = operator(spin_system, ['Lz'], [0])

    # Locate the one-excitation manifold
    # DIV: c029cc35adcf48d0044412
    spin_exc = state(spin_system, ['ZL2', 'BL1'], [0, 1])
    cav_exc = state(spin_system, ['ZL1', 'BL2'], [0, 1])
    one_quant = sps.eye(H_JC.shape[0], format='csc')
    one_quant = one_quant[
        :,
        np.concatenate(
            [
                np.nonzero(np.real(spin_exc.diagonal()) > 0.5)[0],
                np.nonzero(np.real(cav_exc.diagonal()) > 0.5)[0],
            ]
        ),
    ]

    # Detuning range
    delta = 2 * np.pi * np.linspace(-15e6, 15e6, 100)

    # Eigenvalue array
    eig_array = np.zeros((2, 100))

    # Loop over detunings
    for n in range(delta.size):
        # Make the Hamiltonian
        H = delta[n] * Ez + H_JC
        H = (H + H.conj().T) / 2

        # Diagonalise the one-photon manifold
        # DIV: 53eca09b40e95517297e4a
        eig_array[:, n] = np.linalg.eigvalsh((one_quant.conj().T @ H @ one_quant).toarray())

    # Plot one-photon case
    # DIV: 0659754b822753a4627e57
    kfigure()
    plt.plot(1e-6 * delta / (2 * np.pi), 1e-6 * eig_array.T / (2 * np.pi))
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kxlabel('detuning, MHz')
    kylabel('energy levels, MHz')
    kgrid()

    plt.show()

    spinach_capture(delta=delta, eig_array=eig_array)


if __name__ == '__main__':
    jaynes_cummings_a()
