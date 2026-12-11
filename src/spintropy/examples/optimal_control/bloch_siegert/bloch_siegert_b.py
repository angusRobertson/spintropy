"""
Bloch-Siegert shift compensation functionality demo. The
script optimises a universal rotation pulse for a range
of resonance offsets. As the control power is increased,
Bloch-Siegert shift starts to reduce the fidelity unless
it is correctly accounted for.

Translated from bloch_siegert_b.m

Calculation time: minutes.

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from copy import deepcopy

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


def bloch_siegert_b():
    """Bloch-Siegert compensation across a control power sweep."""

    # Magnet field
    sys = {'magnet': 28.18}

    # 100 non-interacting spins at equal intervals
    # within [-100,+100] ppm chemical shift range
    n_spins = 100
    sys['isotopes'] = ['13C'] * n_spins
    inter = {'zeeman': {'scalar': list(np.linspace(-100, 100, n_spins))}}

    # Select a basis set - IK-2 keeps complete basis on each
    # spin in this case, but ignores multi-spin orders
    bas = {'formalism': 'sphten-liouv'}
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up spin states
    Sx = state(spin_system, 'Lx', '13C')
    Sx = Sx / spnorm(Sx)
    Sy = state(spin_system, 'Ly', '13C')
    Sy = Sy / spnorm(Sy)
    Sz = state(spin_system, 'Lz', '13C')
    Sz = Sz / spnorm(Sz)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian
    D, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Optimal control settings
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[D]]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [Sx, Sy, Sz]
    control['rho_targ'] = [-Sz, Sy, Sx]
    control['method'] = 'lbfgs'
    control['max_iter'] = 500
    control['tol_x'] = 1e-4
    control['plotting'] = []

    # Power levels to sweep (rad/s)
    _, gamma_C, _ = spin('13C')
    zeeman_frq = abs(gamma_C * sys['magnet'])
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
        control['bsiegert'] = False
        # DIV: c0a577b294a57ae52fffd2
        setting_a = optimcon(deepcopy(spin_system), control)
        control['bsiegert'] = True
        # DIV: d14319d72b980d78ea787f
        setting_b = optimcon(deepcopy(spin_system), control)

        # Optimisation with and without BSS
        pulse_a, _ = fmaxnewton(setting_a, grape_xy, guess)
        pulse_b, _ = fmaxnewton(setting_b, grape_xy, guess)

        # Evaluation for a system with BSS
        # KEEP: a7999c6ffddf14cdff9518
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
    _ylim_padded()
    klegend(['GRAPE', 'GRAPE + BSS'], loc='center right')

    # DIV: a2adf635f1d1a4374bcc63
    plt.show()


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Fit the vertical limits to the data range plus a margin
    # DIV: 2efcc9af766f37200b3328
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    bloch_siegert_b()
