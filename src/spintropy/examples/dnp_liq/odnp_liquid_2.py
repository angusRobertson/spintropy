"""
Overhauser type DNP in liquid phase at room temperature, after a perfect
inversion pulse on the electron ESR signal. The simulation uses Redfield
theory to account for the dipolar cross-relaxation.

Translated from odnp_liquid_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import (
    basis,
    create,
    dnp_time_dep,
    equilibrium,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    liquid,
    operator,
    spinach_capture,
    state,
    step,
)


def odnp_liquid_2():
    """Overhauser DNP after electron inversion pulse."""

    # Spin system
    sys = {}
    sys['magnet'] = 3.4
    sys['isotopes'] = ['1H', '1H', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'matrix': [np.diag([5.0, 5.0, 5.0]), np.diag([5.0, 5.0, 5.0]), np.diag([2.0023, 2.0025, 2.0027])]
    }

    # Coordinates (Angstrom)
    inter['coordinates'] = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0]), np.array([0.0, 0.0, 1.5])]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298
    inter['tau_c'] = [10e-12]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Electron control operator
    Lx = operator(spin_system, 'Lx', 'E')

    # Inversion pulse on the electron
    rho0 = step(spin_system, Lx, rho_eq, np.pi)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = rho0
    parameters['coil'] = sps.hstack(
        [state(spin_system, ['Lz'], [0]), state(spin_system, ['Lz'], [1]), state(spin_system, ['Lz'], [2])]
    )
    parameters['mw_pwr'] = 0
    parameters['mw_off'] = 0
    parameters['mw_oper'] = operator(spin_system, 'Lx', 'E')
    parameters['ez_oper'] = operator(spin_system, 'Lz', 'E')
    parameters['dt'] = 1e-6
    parameters['nsteps'] = int(1e3)

    # Simulation
    answer = liquid(spin_system, dnp_time_dep, parameters, 'esr')

    # Plotting
    kfigure()
    x_axis = np.linspace(0, 1000, 1001)

    # Electron Z magnetisation
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(x_axis, np.real(answer[2, :]))
    kxlabel('time, microseconds', ax=ax1)
    kgrid(ax=ax1)
    kylabel(r'$\langle E_{\rm{Z}} \rangle$', ax=ax1)
    _xlim_tight(ax1)
    _ylim_padded(ax1)

    # Proton Z magnetisations
    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(x_axis, np.real(answer[0, :]), label='1.5 Angstrom from electron')
    ax2.plot(x_axis, np.real(answer[1, :]), label='2.5 Angstrom from electron')
    kxlabel('time, microseconds', ax=ax2)
    kgrid(ax=ax2)
    kylabel(r'$\langle H_{\rm{Z}} \rangle$', ax=ax2)
    klegend(ax=ax2, loc='best')
    _xlim_tight(ax2)
    _ylim_padded(ax2)

    plt.show()

    spinach_capture(x_axis=x_axis, answer=answer)


def _xlim_tight(ax: Axes) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Fit the horizontal limits to the data range
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Fit the vertical limits to the data range plus 7% of it on each side
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    odnp_liquid_2()
