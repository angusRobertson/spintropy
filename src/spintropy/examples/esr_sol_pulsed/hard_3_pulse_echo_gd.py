"""
Gadolinium(III) DEER echo experiment. The calculation is done by
brute-force time propagation and powder averaging. Outermost ZFS
transition is excited by the probe pulse and the central transi-
tion is excited by the pump pulse. Pulses are assumed to be hard.

Note: gadolinium spin echo is very sharp and difficult to catch in
      simulations because they do not include zero-field splitting
      distributions found in experimental systems.

Translated from hard_3_pulse_echo_gd.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    nurit.manukovsky@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

import matplotlib.pyplot as plt

from spintropy import basis, create, deer_3p_hard_echo, kfigure, kgrid, kxlabel, pauli, powder, spinach_capture, state


def hard_3_pulse_echo_gd():
    """Gadolinium(III) DEER echo experiment with outermost ZFS transition."""

    # Spin system properties
    sys = {}
    sys['magnet'] = 3.5
    D = 0.56e9
    sys['isotopes'] = ['E8', 'E8']
    inter = {}
    inter['zeeman'] = {'scalar': [2.002319, 2.002319]}
    inter['coordinates'] = [[0, 0, 0], list(29.5 * np.array([0, 1, 0]))]
    inter['coupling'] = {'eigs': [[None, None], [None, None]], 'euler': [[None, None], [None, None]]}
    inter['coupling']['eigs'][0][0] = [D / 3, D / 3, -2 * D / 3]
    inter['coupling']['eigs'][1][1] = [D / 3, D / 3, -2 * D / 3]
    inter['coupling']['euler'][0][0] = [0, 0, 0]
    inter['coupling']['euler'][1][1] = [0, np.pi / 2, 0]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Probe pulse operator
    sigma = pauli(2)
    sigma_p = np.zeros((8, 8), dtype=complex)
    sigma_p[6:8, 6:8] = sigma['p'].toarray() if sps.issparse(sigma['p']) else sigma['p']
    Ep_prob = sps.kron(sps.csc_matrix(sigma_p), sps.eye(8), format='csc')

    # Pump pulse operator
    sigma = pauli(2)
    sigma_p = np.zeros((8, 8), dtype=complex)
    sigma_p[3:5, 3:5] = sigma['p'].toarray() if sps.issparse(sigma['p']) else sigma['p']
    Ep_pump = sps.kron(sps.eye(8), sps.csc_matrix(sigma_p), format='csc')

    # Sequence parameters
    parameters = {}
    parameters['rho0'] = state(spin_system, 'Lz', 'E8')
    parameters['ex_prob'] = (Ep_prob + Ep_prob.conj().T) / 2
    parameters['ex_pump'] = (Ep_pump + Ep_pump.conj().T) / 2
    parameters['coil'] = state(spin_system, ['L+'], [0])
    parameters['spins'] = ['E8']
    parameters['ta'] = 2e-6
    parameters['tb'] = 1e-6
    parameters['tc'] = 0.5e-7
    parameters['nsteps'] = 500
    parameters['grid'] = 'rep_2ang_1600pts_sph'

    # Pulse sequence
    echo = powder(spin_system, deer_3p_hard_echo, parameters, 'deer')

    # Build the time axis
    time_axis = np.linspace(-parameters['tc'] / 2, +parameters['tc'] / 2, parameters['nsteps'] + 1)

    # Plotting
    kfigure()
    plt.plot(1e6 * time_axis, np.imag(echo))
    kgrid()
    kxlabel('time, microseconds')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.show()

    spinach_capture(time_axis=time_axis, echo=echo)


if __name__ == '__main__':
    hard_3_pulse_echo_gd()
