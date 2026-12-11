"""
A simple saturation-recovery experiment.

Translated from sat_rec_1.m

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
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    relaxation,
    spinach_capture,
    state,
    step,
)


def sat_rec_1():
    """Simple saturation-recovery experiment."""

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

    # Initial state - unit
    rho = state(spin_system, 'E', '1H')

    # Detection state
    coil = state(spin_system, 'Lz', '1H')

    # Static Hamiltonian superoperator
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Pulse operator
    Lx = operator(spin_system, 'Lx', '1H')

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Inversion pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Evolution (1000 steps, 1.0 ms each)
    answer = evolution(spin_system, H + 1j * R, coil, rho, 1e-3, 1000, 'observable')

    # Plotting
    kfigure()
    x_axis = np.linspace(0, 1, 1001)
    plt.plot(x_axis, np.real(answer))
    kylabel('$S_{\\rm{Z}}$ expectation value')
    kxlabel('time, seconds')
    plt.xlim([x_axis[0], x_axis[-1]])
    kgrid()
    plt.show()

    spinach_capture(x_axis=x_axis, answer=answer)


if __name__ == '__main__':
    sat_rec_1()
