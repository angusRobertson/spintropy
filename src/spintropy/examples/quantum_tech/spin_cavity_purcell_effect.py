"""
Cavity-induced spin relaxation in the EPR Purcell regime.
Coherent Jaynes-Cummings exchange is combined with rapid
cavity damping in Liouville space, producing relaxation of
the spin excitation by the NMR mechanism known as relaxation
of the second kind.

Translated from spin_cavity_purcell_effect.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

import matplotlib.pyplot as plt

from spintropy import (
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
    operator,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)


def spin_cavity_purcell_effect():
    """Cavity-induced spin relaxation in the EPR Purcell regime."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['E', 'C3']

    # Formalism and basis
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

    # Purcell parameters
    coupling = 0.35e6
    detuning = 2 * np.pi * np.linspace(-8e6, 8e6, 301)
    loss_rates = 2 * np.pi * np.array([2e6, 4e6, 8e6, 16e6])

    # Preallocate rate array
    rates = np.zeros((detuning.size, loss_rates.size))

    # Loop over cavity loss rates
    for n in range(loss_rates.size):
        # Generators of the resonant damped spin-cavity device
        spin_system, Hjc, R = _purcell_device(sys, bas, coupling, loss_rates[n])

        # Spin detuning superoperator
        spin_ham = operator(spin_system, 'Lz', 0)

        # Extract Purcell rates from Liouvillian slow modes
        for k in range(detuning.size):
            # Assemble the dissipative Liouvillian at this detuning
            L = -1j * (Hjc + detuning[k] * spin_ham) + R

            # Convert the slow spin-amplitude mode into a population rate
            # DIV: 77161044b90a0f362f6c50
            decay_modes = np.linalg.eigvals(np.asarray(L))
            decay_modes = decay_modes[np.real(decay_modes) < -1e-3]
            rates[k, n] = -2 * np.max(np.real(decay_modes))

    # Validate resonant second-kind relaxation
    # DIV: f4bd42a943c8c5c5b9992c
    if rates[int(np.ceil(rates.shape[0] / 2)) - 1, 1] <= rates[0, 1]:
        raise RuntimeError('Purcell rate is not resonantly enhanced.')

    # Validate the resonant rate against the exact two-level Purcell rate
    g_rad = 2 * np.pi * coupling
    kappa_ref = loss_rates[1]
    purcell = kappa_ref / 2 - np.sqrt(kappa_ref**2 / 4 - 4 * g_rad**2)
    if abs(rates[int(np.ceil(rates.shape[0] / 2)) - 1, 1] - purcell) > 1e-4 * purcell:
        raise RuntimeError('resonant Purcell rate does not match the exact expression.')

    # Rebuild the generators at the reference loss rate
    spin_system, Hjc, R = _purcell_device(sys, bas, coupling, loss_rates[1])
    spin_ham = operator(spin_system, 'Lz', 0)

    # Pick representative detunings for survival curves
    time_axis = np.linspace(0, 40e-6, 250)
    det_pick = 2 * np.pi * np.array([0, 2e6, 6e6])
    survival = np.zeros((time_axis.size, det_pick.size))
    rho_vec = state(spin_system, ['ZL2', 'BL1'], [0, 1])
    # DIV: 310f29861d00b36542f2d8
    spin_obs = rho_vec.conj().T

    # Simulate spin excitation survival under cavity damping
    for n in range(det_pick.size):
        # Assemble the dissipative Liouvillian at this detuning
        L = -1j * (Hjc + det_pick[n] * spin_ham) + R

        # Propagate the density matrix in Liouville space
        for k in range(time_axis.size):
            survival[k, n] = np.real(spin_obs @ (expm(np.asarray(L) * time_axis[k]) @ rho_vec))[0, 0]

    # Validate the survival dynamics
    if survival[-1, 0] >= survival[-1, -1]:
        raise RuntimeError('resonant Purcell relaxation is not faster than off-resonant relaxation.')

    # Plot Liouvillian rates and survival dynamics
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(detuning / (2 * np.pi * 1e6), rates / (2 * np.pi * 1e3), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('spin-cavity detuning, MHz')
    kylabel(r'$\Gamma_P/2\pi$, kHz')
    ktitle('Liouvillian Purcell rate')
    klegend(
        [r'$\kappa/2\pi$=2 MHz', r'$\kappa/2\pi$=4 MHz', r'$\kappa/2\pi$=8 MHz', r'$\kappa/2\pi$=16 MHz'],
        loc='best',
    )
    plt.subplot(1, 2, 2)
    plt.plot(1e6 * time_axis, survival, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('spin excitation survival')
    ktitle('Purcell decay curves')
    klegend(['0 MHz', '2 MHz', '6 MHz'], loc='best')

    plt.show()

    spinach_capture(detuning=detuning, rates=rates, time_axis=time_axis, survival=survival)


# Generators of a resonant damped spin-cavity device
# DIV: 3d63093ebbdccd32bbedbf
def _purcell_device(sys, bas, coupling, loss_rate):
    """Generators of a resonant damped spin-cavity device."""

    # DIV: e1ac0bb6f3f5dae030e57e
    inter = {'modes': {'frqs': [None, 0]}}
    inter['modes']['linewidths'] = [None, loss_rate / (2 * np.pi)]
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = coupling
    # KEEP: dd58508d9a578847b8110c
    inter['temperature'] = 0
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    # KEEP: 92751bc112dee50a7a8bad
    Hjc, _ = hamiltonian(assume(spin_system, 'cavity'), 'comm')
    R = relaxation(spin_system)

    return spin_system, Hjc, R


if __name__ == '__main__':
    spin_cavity_purcell_effect()
