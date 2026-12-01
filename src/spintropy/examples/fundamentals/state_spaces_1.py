"""
Correlation order dynamics in a pulse-acquire experiment on
strychnine. Set to reproduce Figure 4 from our state space
restriction accuracy analysis paper:

            http://dx.doi.org/10.1063/1.3624564

Run time: hours (much faster on a Tesla A100 GPU)

Translated from state_spaces_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    evolution,
    hamiltonian,
    kfigure,
    relaxation,
    spinach_capture,
    state,
    strychnine,
    trajan,
)

import matplotlib.pyplot as plt


@add_citation('Karabanov2011', 'State space restriction accuracy analysis')
def state_spaces_1():
    """Correlation order dynamics in pulse-acquire on strychnine."""

    # Read spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['inter_level'] = 7
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'
    bas['projections'] = [1]

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

    # Algorithmic options
    sys['disable'] = ['trajlevel']
    # Add 'gpu' if a GPU is available
    sys['enable'] = ['greedy']

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial condition
    rho = state(spin_system, 'L+', '1H')

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Liouvillian
    H, _ = hamiltonian(spin_system)
    L = H + 1j * relaxation(spin_system)

    # Trajectory generation
    traj = evolution(spin_system, L, [], rho, 1e-3, 1000, 'trajectory')

    # Trajectory analysis
    kfigure()
    trajan(spin_system, traj, 'correlation_order')
    plt.axis([0, 1000, 1e-7, 10])
    plt.gca().set_yscale('log')
    plt.show()

    spinach_capture(traj=traj)


if __name__ == '__main__':
    state_spaces_1()
