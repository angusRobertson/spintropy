"""
Contributions from different orders of spin correlation to the system
trajectory in the pulse-acquire 1H NMR simulation of anti-3,5-difluo-
roheptane (16 spins). Different curves correspond the norms of the pro-
jection of the density matrix into the subspace of one-, two-, three-,
etc. spin correlations. The two traces in the lower part of the figure
correspond to nine- and ten-spin correlations -- it is clear that for
practical simulation purposes, even in the absence of relaxation, only
correlations of up to eight spins need to be accounted for.

Translated from state_spaces_2.m

Calculation time: minutes, faster with a GPU.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import assume, basis, create, evolution, hamiltonian, kfigure, spinach_capture, state, trajan

import matplotlib.pyplot as plt


def state_spaces_2():
    """Correlation order dynamics in anti-3,5-difluoroheptane."""

    # Magnet induction
    sys = {}
    sys['magnet'] = 11.7464

    # Isotopes
    # fmt: off
    sys['isotopes'] = ['12C', '12C', '12C', '12C', '12C', '12C', '12C',
                       '1H', '1H', '19F', '1H', '1H', '1H', '1H', '1H',
                       '1H', '1H', '19F', '1H', '1H', '1H', '1H', '1H']
    # fmt: on

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [None] * 23}
    inter['zeeman']['scalar'][13] = 1.0092
    inter['zeeman']['scalar'][14] = 1.0092
    inter['zeeman']['scalar'][15] = 1.0092
    inter['zeeman']['scalar'][20] = 1.0092
    inter['zeeman']['scalar'][21] = 1.0092
    inter['zeeman']['scalar'][22] = 1.0092
    inter['zeeman']['scalar'][10] = 4.6834
    inter['zeeman']['scalar'][16] = 4.6834
    # The next two are actually -184.1865, but that does not matter here, and zero is faster
    inter['zeeman']['scalar'][9] = 0.0000
    inter['zeeman']['scalar'][17] = 0.0000
    inter['zeeman']['scalar'][7] = 1.7970
    inter['zeeman']['scalar'][8] = 1.7970
    inter['zeeman']['scalar'][12] = 1.6942
    inter['zeeman']['scalar'][19] = 1.6942
    inter['zeeman']['scalar'][18] = 1.6370
    inter['zeeman']['scalar'][11] = 1.6370

    # J-couplings
    inter['coupling'] = {'scalar': [[None] * 23 for _ in range(23)]}
    inter['coupling']['scalar'][18][19] = -14.4404
    inter['coupling']['scalar'][16][7] = 2.1802
    inter['coupling']['scalar'][16][8] = 10.0564
    inter['coupling']['scalar'][16][18] = 4.5308
    inter['coupling']['scalar'][16][19] = 7.5739
    inter['coupling']['scalar'][11][12] = -14.4404
    inter['coupling']['scalar'][10][7] = 10.0564
    inter['coupling']['scalar'][10][8] = 2.1802
    inter['coupling']['scalar'][10][11] = 4.5308
    inter['coupling']['scalar'][10][12] = 7.5739
    inter['coupling']['scalar'][7][8] = -15.1172
    inter['coupling']['scalar'][9][7] = 14.0478
    inter['coupling']['scalar'][9][8] = 38.0147
    inter['coupling']['scalar'][9][10] = 49.6307
    inter['coupling']['scalar'][9][12] = 18.4317
    inter['coupling']['scalar'][9][11] = 27.7945
    inter['coupling']['scalar'][17][8] = 14.0478
    inter['coupling']['scalar'][17][7] = 38.0147
    inter['coupling']['scalar'][17][16] = 49.6307
    inter['coupling']['scalar'][17][19] = 18.4317
    inter['coupling']['scalar'][17][18] = 27.7945
    inter['coupling']['scalar'][9][17] = 1.2295
    inter['coupling']['scalar'][11][13] = 7.45
    inter['coupling']['scalar'][11][14] = 7.45
    inter['coupling']['scalar'][11][15] = 7.45
    inter['coupling']['scalar'][12][13] = 7.45
    inter['coupling']['scalar'][12][14] = 7.45
    inter['coupling']['scalar'][12][15] = 7.45
    inter['coupling']['scalar'][18][20] = 7.45
    inter['coupling']['scalar'][18][21] = 7.45
    inter['coupling']['scalar'][18][22] = 7.45
    inter['coupling']['scalar'][19][20] = 7.45
    inter['coupling']['scalar'][19][21] = 7.45
    inter['coupling']['scalar'][19][22] = 7.45

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-0'
    bas['inter_level'] = 1
    bas['manual'] = np.zeros((3, 23), dtype=bool)
    bas['manual'][0, [13, 14, 15, 11, 12, 9, 10, 7, 8]] = True
    bas['manual'][1, [11, 12, 9, 10, 7, 8, 16, 17, 18, 19]] = True
    bas['manual'][2, [7, 8, 16, 17, 18, 19, 20, 21, 22]] = True
    bas['sym_group'] = ['S3', 'S3']
    # The two methyl groups, the spins that carry the 1.0092 ppm shift above
    bas['sym_spins'] = [[13, 14, 15], [20, 21, 22]]
    bas['longitudinal'] = [['19F']]
    bas['projections'] = [1]

    # Prevent automatic state dropout
    sys['disable'] = ['zte']

    # GPU is useful here
    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial condition
    rho = state(spin_system, 'L+', '1H')

    # Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Trajectory calculation
    traj = evolution(spin_system, H, [], rho, 1e-3, 1000, 'trajectory')

    # Trajectory analysis by spin correlation order
    kfigure()
    trajan(spin_system, traj, 'correlation_order')
    plt.gca().set_xmargin(0.0)
    plt.ylim([1e-6, 3])
    plt.gca().set_yscale('log')
    plt.show()

    spinach_capture(traj=traj)


if __name__ == '__main__':
    state_spaces_2()
