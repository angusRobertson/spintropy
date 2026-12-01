"""
GRAPE preparation of a cavity Fock state through a dispersively
coupled qubit using smooth band-limited drives. The controls are
expanded in an orthonormal basis of slow sine and cosine waves,
and the optimisation runs over the expansion coefficients, so
that the resulting pulses are hardware-friendly smooth envelopes
rather than free piecewise-constant switches. Compare with the
piecewise-constant treatment in cavity_fock_grape_a.py; model and
parameters follow the smooth pulse bosonic GRAPE example of the
paraqeet package.

Translated from cavity_fock_grape_b.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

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
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    propagator,
    spinach_capture,
    state,
    wave_basis,
)


def cavity_fock_grape_b():
    """Band-limited GRAPE preparation of a cavity Fock state through a dispersively coupled qubit."""

    # Magnet field
    sys = {'magnet': 0}

    # Truncated cavity mode and a qubit
    sys['isotopes'] = ['C4', 'E']

    # Cavity on resonance with its drive
    # DIV: 7beca32549bdf6e439cb48
    inter = {'modes': {'frqs': [0, None]}}

    # Dispersive coupling to the qubit
    inter['modes']['dispersive'] = [[None, None], [None, None]]
    inter['modes']['dispersive'][0][1] = 656.2e3

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: 16d338d4313c13fdfe1257
    H, _ = hamiltonian(assume(spin_system, 'cavity'))

    # Quadrature control operators of the cavity and the qubit
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    Lx = operator(spin_system, 'Lx', 1)
    Ly = operator(spin_system, 'Ly', 1)
    ops = [(Cr + An) / 2, 1j * (Cr - An) / 2, Lx, Ly]

    # Vacuum cavity and cavity Fock state two, qubit in the upper level
    rho_init = state(spin_system, ['BL1', 'ZL2'], [0, 1])
    rho_targ = state(spin_system, ['BL3', 'ZL2'], [0, 1])
    # DIV: 7af3fafb09163f668ff7d6
    rho_init = rho_init / spnorm(rho_init, 'fro')
    rho_targ = rho_targ / spnorm(rho_targ, 'fro')

    # Band-limited orthonormal waveform basis
    # GAP: ef50697448e2efbd81ea40
    wave_set = np.hstack([wave_basis('sine_waves', 2, 40), wave_basis('cosine_waves', 3, 40)]).T

    # Define control parameters
    control = {}
    control['isotopes'] = ['C4', 'E']
    control['channels'] = [1, 1, 2, 2]
    control['drifts'] = [[H]]
    control['operators'] = ops
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]
    control['basis'] = wave_set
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

    # Deterministic asymmetric coefficient guess
    # fmt: off
    guess = np.array([[0.3, 0.1, 0.5, 0.1, 0.0],
                      [0.0, 0.1, 0.0, 0.1, 0.0],
                      [0.3, 0.0, 0.5, 0.0, 0.1],
                      [0.1, 0.0, 0.0, 0.1, 0.0]])
    # fmt: on

    # Run the optimisation, get basis coefficients
    # DIV: 386435cbe282bf0b5c1a1a
    coeffs, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Reassemble the smooth time-domain pulse
    pulse = coeffs @ wave_set

    # Recompute the transfer fidelity by direct propagation
    # DIV: 281586de3ac51a9c65cf39
    pwr_level = float(spin_system['control']['pwr_levels'][0])
    rho = rho_init
    for n in range(spin_system['control']['pulse_dt'].size):
        slice_ham = H + pwr_level * (
            pulse[0, n] * ops[0] + pulse[1, n] * ops[1] + pulse[2, n] * ops[2] + pulse[3, n] * ops[3]
        )
        P = propagator(spin_system, slice_ham, spin_system['control']['pulse_dt'][n])
        rho = P @ rho @ P.conj().T
    # DIV: 6769a69a7004468e456e60
    fid = float(np.real(np.sum((rho_targ.conj().T @ rho).diagonal())))

    # Validate the optimisation
    if fid < 0.80:
        raise RuntimeError('band-limited GRAPE optimisation did not converge.')

    # Slice midpoint time axis of the optimised pulse
    dts = spin_system['control']['pulse_dt']
    time_axis = 1e6 * (np.cumsum(dts) - dts / 2)

    # Plot the smooth control envelopes
    kfigure()
    plt.plot(time_axis, pwr_level * pulse.T / (2 * np.pi * 1e6), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('control amplitudes, MHz')
    ktitle('band-limited optimal controls')
    klegend(['cavity X', 'cavity Y', 'qubit X', 'qubit Y'], loc='best')

    plt.show()

    # DIV: 646aa398a8f6844c5e4687
    spinach_capture(coeffs=coeffs, pulse=pulse, fid=fid, time_axis=time_axis)


if __name__ == '__main__':
    cavity_fock_grape_b()
