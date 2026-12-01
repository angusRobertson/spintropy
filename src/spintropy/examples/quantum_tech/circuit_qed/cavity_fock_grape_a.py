"""
GRAPE preparation of a cavity Fock state through a dispersively
coupled qubit, using piecewise-constant drives on both the cavity
and the qubit. A linear drive alone cannot make a Fock state out
of the vacuum of a harmonic mode; the qubit conditions the cavity
phase through the dispersive shift and thereby provides the
required nonlinearity. The optimisation is run at two Fock space
truncations; the pulse optimised in the smaller space underperforms
when it is re-evaluated in the larger one - optimal control
solutions must be converged with respect to the Fock space
truncation. Model and parameters from the bosonic GRAPE example of
the paraqeet package.

Translated from cavity_fock_grape_a.m

Calculation time: minutes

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
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    kgrid,
    ktitle,
    kylabel,
    num2str,
    operator,
    optimcon,
    propagator,
    spinach_capture,
    state,
)


def cavity_fock_grape_a():
    """GRAPE preparation of a cavity Fock state through a dispersively coupled qubit."""

    # Cavity truncation levels to compare
    trunc_labels = ['C3', 'C4']

    # Preallocate pulse and fidelity storage
    pulses = [None, None]
    fids = np.zeros(3)

    # Loop over the cavity truncations
    for m in range(2):
        # Magnet field
        sys = {'magnet': 0}

        # Truncated cavity mode and a qubit
        sys['isotopes'] = [trunc_labels[m], 'E']

        # Cavity on resonance with its drive
        # DIV: 0f1b3069ab8ffe7b201f4d
        inter = {'modes': {'frqs': [0, None]}}

        # Dispersive coupling to the qubit
        # DIV: cde43e9aeb8811f52a26ba
        inter['modes']['dispersive'] = [[None, None], [None, None]]
        inter['modes']['dispersive'][0][1] = 656.2e3

        # Formalism and basis
        bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Drift Hamiltonian from the declared interactions
        # DIV: f4f0c543289f443c4b6848
        H, _ = hamiltonian(assume(spin_system, 'cavity'), 'comm')

        # Quadrature control operators of the cavity and the qubit
        Cr = operator(spin_system, 'C', 0)
        An = operator(spin_system, 'A', 0)
        Lx = operator(spin_system, 'Lx', 1)
        Ly = operator(spin_system, 'Ly', 1)
        ops = [(Cr + An) / 2, 1j * (Cr - An) / 2, Lx, Ly]

        # Vacuum cavity and cavity Fock state two, qubit in the upper level
        rho_init = state(spin_system, ['BL1', 'ZL2'], [0, 1])
        rho_targ = state(spin_system, ['BL3', 'ZL2'], [0, 1])
        rho_init = rho_init / sps.linalg.norm(rho_init, 'fro')
        rho_targ = rho_targ / sps.linalg.norm(rho_targ, 'fro')

        # Define control parameters
        control = {}
        control['isotopes'] = [trunc_labels[m], 'E']
        control['channels'] = [1, 1, 2, 2]
        control['drifts'] = [[H]]
        control['operators'] = ops
        control['rho_init'] = [rho_init]
        control['rho_targ'] = [rho_targ]
        control['pwr_levels'] = 1.76828e7
        control['pulse_dt'] = 33e-9 * np.ones(40)
        control['penalties'] = ['NS']
        control['p_weights'] = 0.001
        control['method'] = 'lbfgs'
        control['max_iter'] = 300

        # Plots during optimisation
        control['plotting'] = ['xy_controls']

        # Spinach housekeeping
        spin_system = optimcon(spin_system, control)

        # Gaussian initial guess on the in-phase channels
        env = np.exp(-((33e-9 * (np.arange(1, 41) - 0.5) - 0.66e-6) ** 2) / (2 * (1.32e-6 / 8) ** 2))
        guess = np.vstack([0.7 * env, 0 * env, 0.7 * env, 0 * env])

        # Run the optimisation, get normalised pulse
        # DIV: bec6f5e473ec463df95cba
        pulses[m], _ = fmaxnewton(spin_system, grape_xy, guess)

        # Recompute the transfer fidelity by direct propagation
        fids[m] = _pulse_fidelity(spin_system, H, ops, pulses[m], rho_init, rho_targ)

    # Re-evaluate the small truncation pulse in the larger space
    fids[2] = _pulse_fidelity(spin_system, H, ops, pulses[0], rho_init, rho_targ)

    # Validate the optimisations
    if (fids[0] < 0.95) or (fids[1] < 0.95):
        raise RuntimeError('GRAPE optimisation did not converge.')

    # Report the Fock truncation convergence lesson
    print('Fidelity lost by transplanting the N=3 pulse into N=4: ' + num2str(fids[1] - fids[2]))

    # Plot the fidelity comparison
    # DIV: 6bf17e8f940765006a29b5
    kfigure()
    plt.bar(np.arange(1, 4), fids)
    kgrid()
    plt.gca().set_xticks(np.arange(1, 4))
    plt.gca().set_xticklabels(['opt & eval N=3', 'opt & eval N=4', 'opt N=3, eval N=4'])
    kylabel('Fock state transfer fidelity')
    ktitle('Fock space truncation convergence')

    plt.show()

    spinach_capture(fids=fids)


# Transfer fidelity of a piecewise-constant pulse
def _pulse_fidelity(spin_system, H, ops, pulse, rho_init, rho_targ):
    """Transfer fidelity of a piecewise-constant pulse."""

    rho = rho_init
    for n in range(pulse.shape[1]):
        # DIV: b05f6a6de5b382b0adb4f1
        slice_ham = H + spin_system['control']['pwr_levels'].item() * (
            pulse[0, n] * ops[0] + pulse[1, n] * ops[1] + pulse[2, n] * ops[2] + pulse[3, n] * ops[3]
        )
        P = propagator(spin_system, slice_ham, spin_system['control']['pulse_dt'][n])
        rho = P @ rho @ P.conj().T
    return np.real(np.trace(rho_targ.conj().T @ rho))


if __name__ == '__main__':
    cavity_fock_grape_a()
