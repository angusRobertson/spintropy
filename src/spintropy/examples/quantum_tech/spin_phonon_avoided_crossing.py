"""
Avoided crossing between an electron spin transition and a
quantised phonon mode in the resonant spin-phonon exchange
model. The phonon is requested with the V# particle syntax.

Translated from spin_phonon_avoided_crossing.m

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
    ktitle,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


def spin_phonon_avoided_crossing():
    """Avoided crossing between an electron spin transition and a quantised phonon mode."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['E', 'V3']

    # Resonant phonon mode in the rotating frame
    # DIV: 088af87bf9859dbacc9a79
    inter = {'modes': {}}
    inter['modes']['frqs'] = [None, 0]
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 4e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Exchange Hamiltonian, 'cavity' is the set that keeps spin-mode exchange
    spin_system = assume(spin_system, 'cavity')
    # DIV: aa3583d83d9cfe509bb6e5
    action, _ = hamiltonian(spin_system, 'comm')
    action = (action + action.conj().T) / 2

    # Spin operator
    electron_z = operator(spin_system, 'Lz', 0)

    # Coupling parameters
    g = 2 * np.pi * inter['modes']['exchange'][0][1]
    detuning = 2 * np.pi * np.linspace(-20e6, 20e6, 121)

    # Locate the one-excitation manifold
    # DIV: 8bddffe890fc77c8ece5ee
    spin_exc = state(spin_system, ['ZL2', 'BL1'], [0, 1])
    phon_exc = state(spin_system, ['ZL1', 'BL2'], [0, 1])
    one_quant = sps.eye(action.shape[0], format='csc')
    spin_idx = np.nonzero(np.real(spin_exc.diagonal()) > 0.5)[0]
    phon_idx = np.nonzero(np.real(phon_exc.diagonal()) > 0.5)[0]
    one_quant = one_quant[:, np.concatenate([spin_idx, phon_idx])]

    # Preallocate the eigenvalue array
    levels = np.zeros((2, detuning.size))

    # Sweep the spin-phonon detuning
    for n in range(detuning.size):
        # Build the rotating-frame Hamiltonian
        H = detuning[n] * electron_z + action

        # Extract the dressed one-quantum doublet
        H = one_quant.conj().T @ H @ one_quant
        levels[:, n] = np.sort(np.real(np.linalg.eigvals(H.toarray()))) / (2 * np.pi * 1e6)

    # Validate the resonant avoided-crossing gap
    # KEEP: 7c95c35cf8564cfd327e96
    gap = np.min(levels[1, :] - levels[0, :])
    if np.abs(gap - 2 * g / (2 * np.pi * 1e6)) > 1e-6:
        raise RuntimeError('spin-phonon avoided-crossing gap is inconsistent.')

    # Plot the avoided crossing
    # DIV: 79a28dc095c0b87b02e011
    kfigure()
    plt.plot(detuning / (2 * np.pi * 1e6), levels.T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('spin-phonon detuning, MHz')
    kylabel('dressed energy, MHz')
    ktitle('spin-phonon avoided crossing')

    plt.show()

    spinach_capture(detuning=detuning, levels=levels, gap=gap)


if __name__ == '__main__':
    spin_phonon_avoided_crossing()
