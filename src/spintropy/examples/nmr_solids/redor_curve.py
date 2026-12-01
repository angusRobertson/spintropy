"""
REDOR dephasing curve for a simple 13C-15N spin pair using
Fokker-Planck MAS formalism.

Translated from redor_curve.m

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

from spintropy import basis, create, kfigure, kgrid, kxlabel, kylabel, redor, singlerot, spinach_capture, state


def redor_curve():
    """REDOR dephasing curve for a 13C-15N pair under magic angle spinning."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['13C', '15N']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.0, 0.0]},
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.47])],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['trajlevel']
    sys['enable'] = ['prop_cache']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # REDOR setup
    parameters = {
        'spins': ['13C', '15N'],
        'rate': 10000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 9,
        'grid': 'leb_2ang_rank_23',
        'ncycles': np.arange(0, 49),
        'rho0': state(spin_system, 'Lx', '13C'),
        'coil': state(spin_system, 'Lx', '13C'),
        'verbose': 0,
    }

    # Simulation
    curve = singlerot(spin_system, redor, parameters, 'nmr')

    # Normalised REDOR difference
    # DIV: 4e4d11e3e8550e5510f1a8
    redor_diff = np.real(curve[2, :] / curve[0, :])

    # Plotting
    kfigure()
    plt.plot(parameters['ncycles'], redor_diff)
    kxlabel('REDOR evolution time, rotor cycles')
    kylabel(r'$\Delta S/S_0$')
    kgrid()
    _xlim_tight()

    # Show the figure
    # DIV: ac97a199245190d3c4d0a7
    plt.show()

    spinach_capture(redor_diff=redor_diff)


def _xlim_tight(ax: Axes | None = None) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


if __name__ == '__main__':
    redor_curve()
