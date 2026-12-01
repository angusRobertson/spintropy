"""
Open-system dynamics of a leaky microwave resonator at finite
temperature. A Fock state decays as a downward cascade through
the level ladder, and a coherent state decays with its Poisson
population structure largely preserved; both settle into the
thermal state of the mode. The mean photon number follows the
analytical amplitude damping solution in both cases, up to the
distortion of the weak thermal channel by the Fock space trun-
cation. Model and parameters from the resonator decay example
of the paraqeet package.

Translated from resonator_decay.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import expm

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    coherent,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)


def resonator_decay():
    """Open-system dynamics of a leaky microwave resonator at finite temperature."""

    # Magnet field
    sys = {'magnet': 0}

    # Microwave resonator with five Fock levels
    sys['isotopes'] = ['C5']

    # Resonator frequency
    inter = {'modes': {'frqs': [6.02e9]}}

    # Energy relaxation lifetime
    inter['modes']['lifetimes'] = [10e-9]

    # Temperature of the environment
    inter['temperature'] = 0.050

    # Bose-Einstein occupation at the environment temperature
    n_eq = 1 / (np.exp(6.62607015e-34 * inter['modes']['frqs'][0] / (1.380649e-23 * inter['temperature'])) - 1)

    # Total coherence time from a five microsecond pure dephasing time
    inter['modes']['t2_times'] = [1 / (1 / 5e-6 + (1 + 2 * n_eq) / (2 * inter['modes']['lifetimes'][0]))]

    # Formalism and basis
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Dissipative evolution generator
    # DIV: bb8033a01fc32c1d3c683f
    H, _ = hamiltonian(assume(spin_system, 'labframe'))
    R = relaxation(spin_system)
    G = -1j * H + R

    # Fock state and coherent state as initial conditions
    rho_fock = state(spin_system, 'BL5', 0)
    # DIV: da9d4cd3d15fdf775ffce1
    rho_coh = coherent(spin_system, 0, 1.5)

    # Fock level population detection states
    # DIV: a02cb52ab9d418d85f1323
    coils = sps.hstack(
        [
            state(spin_system, 'BL1', 0),
            state(spin_system, 'BL2', 0),
            state(spin_system, 'BL3', 0),
            state(spin_system, 'BL4', 0),
            state(spin_system, 'BL5', 0),
        ],
        format='csc',
    ).toarray()

    # Time grid of the source calculation
    nsteps = 100
    dt = 1e-9
    time_axis = dt * np.arange(nsteps + 1)

    # Propagator over one time step
    # DIV: 2b9a46c9e9e64a13259009
    P = expm(np.asarray(G) * dt)

    # Preallocate population trajectories
    pops_fock = np.zeros((5, nsteps + 1))
    pops_coh = np.zeros((5, nsteps + 1))

    # Propagate and record Fock level populations
    # DIV: a5002b759f9197e7beb183
    for n in range(nsteps + 1):
        pops_fock[:, n] = np.real(coils.conj().T @ rho_fock).ravel()
        pops_coh[:, n] = np.real(coils.conj().T @ rho_coh).ravel()
        rho_fock = P @ rho_fock
        rho_coh = P @ rho_coh

    # Mean photon numbers from the populations
    n_fock = np.arange(5) @ pops_fock
    n_coh = np.arange(5) @ pops_coh

    # Validate against the analytical solution, Fock truncation limits accuracy
    # KEEP: 483c3106e5bbf9f365a4a0
    kappa = 1 / inter['modes']['lifetimes'][0]
    n_fock_ref = (n_fock[0] - n_eq) * np.exp(-kappa * time_axis) + n_eq
    n_coh_ref = (n_coh[0] - n_eq) * np.exp(-kappa * time_axis) + n_eq
    if np.max(np.abs(n_fock - n_fock_ref)) > 5e-3:
        raise RuntimeError('Fock state photon number deviates from the analytical solution.')
    if np.max(np.abs(n_coh - n_coh_ref)) > 5e-3:
        raise RuntimeError('coherent state photon number deviates from the analytical solution.')

    # Validate the downward cascade order of the population maxima
    # KEEP: 35c5b8505886e042a721e6
    idx_three = np.argmax(pops_fock[3, :])
    idx_two = np.argmax(pops_fock[2, :])
    idx_one = np.argmax(pops_fock[1, :])
    if not ((idx_three < idx_two) and (idx_two < idx_one)):
        raise RuntimeError('Fock cascade maxima are out of order.')

    # Validate the approach to the thermal state
    if np.abs(pops_fock[0, -1] - 1 / (1 + n_eq)) > 2e-3:
        raise RuntimeError('final state is not thermal.')

    # Plot the population dynamics for both initial states
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(1e9 * time_axis, pops_fock.T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('Fock level populations')
    ktitle(r'Fock state $|4\rangle$ decay')
    klegend([r'$|0\rangle$', r'$|1\rangle$', r'$|2\rangle$', r'$|3\rangle$', r'$|4\rangle$'], loc='best')
    plt.subplot(1, 2, 2)
    plt.plot(1e9 * time_axis, pops_coh.T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('Fock level populations')
    ktitle(r'coherent state $|\alpha=1.5\rangle$ decay')
    klegend([r'$|0\rangle$', r'$|1\rangle$', r'$|2\rangle$', r'$|3\rangle$', r'$|4\rangle$'], loc='best')

    plt.show()

    spinach_capture(time_axis=time_axis, pops_fock=pops_fock, pops_coh=pops_coh, n_fock=n_fock, n_coh=n_coh, n_eq=n_eq)


if __name__ == '__main__':
    resonator_decay()
