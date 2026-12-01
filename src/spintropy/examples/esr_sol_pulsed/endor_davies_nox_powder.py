"""
Davies ENDOR simulation for a nitroxide radical. Soft pulses
are simulated using Fokker-Planck formalism. This is a pain-
fully slow brute-force time-domain simulation with explicit
soft pulses and full account of the effect of the orientati-
on selection using a large spherical averaging grid.

Translated from endor_davies_nox_powder.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, endor_davies, kfigure, kgrid, kxlabel, kylabel, powder, spinach_capture, state


def endor_davies_nox_powder():
    """Davies ENDOR simulation for a nitroxide radical powder."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '14N']

    # Magnet field
    sys['magnet'] = 3.5

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.01045, 0.00000, 0.00000], [0.00000, 2.00641, 0.00000], [0.00000, 0.00000, 2.00211]]
    )
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][1] = (
        np.array([[1.2356, 0.0000, 0.6322], [0.0000, 1.1266, 0.0000], [0.6322, 0.0000, 8.2230]]) * 1e7
    )

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['r1_rates'] = [20e6, 0.5e6]
    inter['r2_rates'] = [20e6, 0.5e6]

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E', '14N']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['grid'] = 'rep_2ang_12800pts_sph'
    parameters['offset'] = [-2e8, 0]
    parameters['method'] = 'expm'
    parameters['verbose'] = 0

    # Electron pulse parameters
    parameters['e_rnk'] = 2
    parameters['e_phi'] = np.pi / 2
    parameters['e_frq'] = -300e6
    parameters['e_dur'] = 10e-9
    parameters['e_pwr'] = 2 * np.pi * 16.5e7

    # Nucleus pulse parameters
    parameters['n_rnk'] = 3
    parameters['n_phi'] = np.pi / 2
    parameters['n_frq'] = np.linspace(-80e6, 80e6, 200)
    parameters['n_dur'] = 1e-7
    parameters['n_pwr'] = np.pi * 1e7

    # Simulation
    answer = powder(spin_system, endor_davies, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(parameters['n_frq'] / 1e6, np.real(answer))
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kylabel('(RF on)/(RF off)')
    kxlabel('Nuclear frequency, MHz')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    endor_davies_nox_powder()
