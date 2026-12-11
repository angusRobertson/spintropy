"""
Bloch-Siegert shift compensation functionality demo. The script
optimises a 90-degree pulse (Lz -> Lx) for a single spin on
resonance. As the control power is increased, Bloch-Siegert
shift starts to reduce the fidelity unless it is correctly
accounted for.

Translated from bloch_siegert_a.m

Calculation time: minutes.

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np
from scipy.sparse.linalg import norm as spnorm

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import (
    assume,
    basis,
    create,
    ensemble,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    scale_figure,
    spin,
    state,
)


def bloch_siegert_a():
    """Bloch-Siegert shift compensation in GRAPE pulse optimisation."""

    # Set magnetic field
    sys = {}
    sys['magnet'] = 14.1

    # Set isotopes
    sys['isotopes'] = ['1H']

    # Set interactions
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}

    # Set formalism and basis
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Build and normalise the initial state (Lz)
    rho_init = state(spin_system, ['Lz'], [0])
    rho_init = rho_init / spnorm(rho_init)

    # Build and normalise the target state (Lx)
    rho_targ = state(spin_system, ['Lx'], [0])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')

    # Build the drift Hamiltonian
    D, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Optimal control settings
    control = {}
    control['isotopes'] = ['1H']
    control['channels'] = [1, 1]
    control['drifts'] = [[D]]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]
    control['method'] = 'lbfgs'
    control['max_iter'] = 500
    control['tol_x'] = 1e-4
    control['plotting'] = []

    # Power levels to sweep (rad/s)
    _, gamma_1H, _ = spin('1H')
    zeeman_frq = abs(gamma_1H * sys['magnet'])
    pwr_list = zeeman_frq * np.linspace(1e-3, 1.0, 20)

    # Preallocate results
    fid_a = np.zeros(pwr_list.shape)
    fid_b = np.zeros(pwr_list.shape)

    # Common initial guess
    guess = np.random.randn(2, 50) / 10

    # Loop over control power
    for n in range(pwr_list.size):
        # Set current power
        control['pwr_levels'] = pwr_list[n]

        # Set pulse slice duration
        dt = (np.pi / 100) / control['pwr_levels']
        control['pulse_dt'] = dt * np.ones(50)

        # BSS settings: off, on
        # DIV: be185b399addaad90178fd
        # KEEP: 86142a5c244cd2e64f58f0
        control['bsiegert'] = False
        setting_a = optimcon(copy.deepcopy(spin_system), control)
        control['bsiegert'] = True
        setting_b = optimcon(copy.deepcopy(spin_system), control)

        # Optimisation with and without BSS
        pulse_a, _ = fmaxnewton(setting_a, grape_xy, guess)
        pulse_b, _ = fmaxnewton(setting_b, grape_xy, guess)

        # Evaluation for a system with BSS
        _, fid_a[n], _, _ = ensemble(pulse_a, setting_b)
        _, fid_b[n], _, _ = ensemble(pulse_b, setting_b)

    # Compute relative control powers
    relative_power = pwr_list / zeeman_frq

    # Plotting
    kfigure()
    scale_figure(np.array([1.0, 0.75]))
    plt.plot(relative_power, 1 - fid_a)
    kgrid()
    plt.plot(relative_power, 1 - fid_b)
    plt.gca().set_yscale('log')
    kxlabel(r'relative control power $|\omega_1 / \omega_0|$')
    kylabel('terminal infidelity')
    # DIV: f97a5d2b923ad221e25ca8
    _ylim_padded()
    klegend(['GRAPE', 'GRAPE + BSS'], loc='center right')

    # DIV: 6320b837313949ad57c3c5
    plt.show()


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    bloch_siegert_a()
