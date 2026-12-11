"""
Transverse magnetisation dynamics in a pulse-acquire experiment on
a fatty acid. This example looks at how the magnetisation drifts
around the state space under the influence of strong J-coupling in
the absence of relaxation.

Translated from state_spaces_3.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import create, basis, assume, state, hamiltonian, operator, step, evolution, trajan, fatty_acid, kfigure
from spintropy.kernel.backend import to_cpu

import matplotlib.pyplot as plt


def state_spaces_3():
    """Magnetisation dynamics in pulse-acquire on a fatty acid."""

    # Read spin system properties
    sys, inter = fatty_acid(15)

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy', 'prop_cache']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    rho0 = state(spin_system, 'Lx', '1H')

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Operators
    H, _ = hamiltonian(spin_system)
    Lx = operator(spin_system, 'Lx', '1H')

    # Trajectory generation
    traj = evolution(spin_system, H, [], rho0, 4e-5, 50, 'trajectory')

    # Number of repetitions
    N_rep = 8

    # CPMG loop
    for n in range(N_rep):
        # Pulse
        # DIV: 625a17d94102599feaaf22
        traj[:, -1] = to_cpu(step(spin_system, Lx, traj[:, -1], np.pi))

        # Trajectory generation
        traj_ext = evolution(spin_system, H, [], traj[:, -1], 4e-5, 100, 'trajectory')
        traj = np.column_stack([traj, traj_ext])

    # Trajectory analysis
    kfigure()
    trajan(spin_system, traj, 'correlation_order')
    plt.show()


if __name__ == '__main__':
    state_spaces_3()
