"""
A simple inversion-recovery experiment; longitudinal magnetisation is
monitored as a function of time.

Translated from inv_rec_1.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
    step,
)


def inv_rec_1():
    """Simple inversion-recovery experiment."""

    # Spin system
    sys = {'magnet': 14.1, 'isotopes': ['1H']}

    # Zeeman interactions
    inter = {'zeeman': {'scalar': [1.5]}}

    # Complete basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [5.0]
    inter['r2_rates'] = [5.0]
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Detection state
    coil = state(spin_system, 'Lz', '1H')

    # Static Liouvillian superoperator
    L, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Pulse operator
    Lx = operator(spin_system, 'Lx', '1H')

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Inversion pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Evolution (1000 steps, 1.0 ms each)
    answer = evolution(spin_system, L + 1j * R, coil, rho, 1e-3, 1000, 'observable')

    # Plotting
    kfigure()
    scale_figure(np.array([1.00, 0.65]))
    x_axis = np.linspace(0, 1, 1001)
    plt.plot(x_axis, np.real(answer))
    kylabel('$S_{\\rm{Z}}$ expectation value')
    kxlabel('time, seconds')
    plt.xlim([x_axis[0], x_axis[-1]])
    _ylim_padded()
    kgrid()
    plt.show()

    spinach_capture(x_axis=x_axis, answer=answer)


def _ylim_padded(ax=None):
    """Pads the vertical limits of one set of axes around the data range."""

    # DIV: 94b66ec69c9341f2111174

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    inv_rec_1()
