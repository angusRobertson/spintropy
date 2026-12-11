"""
Stimulated echo stage of the Mims ENDOR pulse sequence on
BDPA. The nuclear pulse is not applied, this is echo dia-
gnostics stage. The echo gets sharper when g-tensor aniso-
tropy is increased.

Run time: seconds.

Translated from endor_mims_echo_bdpa.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    annemarie.kehl@mpinat.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, endor_mims_echo, kfigure, kgrid, kxlabel, kylabel, powder, spinach_capture


def endor_mims_echo_bdpa():
    """Stimulated echo diagnostics for Mims ENDOR on BDPA."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '1H', '1H']

    # Magnet field
    sys['magnet'] = 3.35

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.00263, 0.00000, 0.00000], [0.00000, 2.00260, 0.00000], [0.00000, 0.00000, 2.00257]]
    )
    inter['coupling'] = {'matrix': [[None, None, None], [None, None, None], [None, None, None]]}
    inter['coupling']['matrix'][0][1] = np.array([[7.70, 0.00, 0.00], [0.00, 5.30, 0.00], [0.00, 0.00, 2.00]]) * 1e6
    inter['coupling']['matrix'][0][2] = np.array([[1.00, 0.00, 0.00], [0.00, 1.00, 0.00], [0.00, 0.00, 1.26]]) * 1e6

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    # DIV: 34998e55b363ea8d732cfa
    parameters['electrons'] = 0
    parameters['tau'] = 200e-9
    parameters['n_dur'] = 50e-6
    parameters['grid'] = 'rep_2ang_400pts_sph'
    parameters['nsteps'] = 200

    # Simulation
    answer = powder(spin_system, endor_mims_echo, parameters, 'esr')

    # Plotting
    time_axis = np.linspace(0, 2 * parameters['tau'], parameters['nsteps'] + 1)
    kfigure()
    plt.plot(1e9 * time_axis, np.real(answer))
    plt.gca().set_xmargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('intensity, a.u.')
    plt.show()

    spinach_capture(time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    endor_mims_echo_bdpa()
