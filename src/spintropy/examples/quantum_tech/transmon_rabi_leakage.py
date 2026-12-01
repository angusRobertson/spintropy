"""
Rabi dynamics of a driven four-level transmon in the Duffing
approximation, including leakage into the second and third
excited states. The resonant drive is a part of the rotating
frame Hamiltonian, and all four level populations come from
a single trajectory.

Translated from transmon_rabi_leakage.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import (
    assume,
    basis,
    create,
    evolution,
    hamiltonian,
    hdot,
    int2str,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


def transmon_rabi_leakage():
    """Rabi dynamics of a driven four-level Duffing transmon with leakage."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T4']

    # Resonantly driven transmon in the rotating frame
    # DIV: 268b20264ac87798a83dba
    inter = {'modes': {}}
    inter['modes']['frqs'] = [0]
    inter['modes']['anharms'] = [-250e6]

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: 459c0a829de8f8331736ab
    H, _ = hamiltonian(assume(spin_system, 'cavity'))

    # Resonant drive on the transmon quadrature
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    H = H + 2 * np.pi * 25e6 * (Cr + An) / 2

    # Initial condition
    rho = state(spin_system, 'BL1', 0)

    # Trajectory of the driven transmon
    traj = evolution(spin_system, H, [], rho, 1e-9, 400, 'trajectory')

    # Level populations
    # DIV: 59b61d068fb4ca25acf699
    pops = np.zeros((4, 401))
    for n in range(4):
        coil = state(spin_system, 'BL' + int2str(n + 1), 0)
        pops[n, :] = np.real(np.array([hdot(coil, rho) for rho in traj]))

    # Plot the leakage dynamics
    # DIV: a0389cbe77fdc3c130f997
    time_axis = np.linspace(0, 400, 401)
    kfigure()
    plt.plot(time_axis, pops.T, linewidth=1.5)
    _xlim_tight()
    _ylim_padded()
    kgrid()
    kxlabel('time, ns')
    kylabel('level population')
    ktitle('transmon Rabi dynamics with leakage')
    klegend(['L1', 'L2', 'L3', 'L4'], loc='best')

    # DIV: d549a0ab43781dd784be2d
    plt.show()

    # DIV: 7462e251640c79cbfd82fc
    spinach_capture(time_axis=time_axis, pops=pops)


def _xlim_tight(ax: Axes | None = None) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    # DIV: 7bffb23759446fd9a4fcd7
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: 2fddc00028f609f3b14fa7
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    transmon_rabi_leakage()
