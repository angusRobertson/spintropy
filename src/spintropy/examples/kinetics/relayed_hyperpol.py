"""
Relayed NOE from hyperpolarized water to ALA-GLY dipeptide,
generating Figure S7 from

         https://doi.org/10.1016/j.jmr.2024.107727

Translated from relayed_hyperpol.m

MATLAB implementation author(s):

    Christopher Pötzl

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    kinetics,
    klegend,
    kxlabel,
    kylabel,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Zachrdla2024', 'Relayed proton exchange hyperpolarization')
def relayed_hyperpol():
    """Relayed NOE from hyperpolarized water to ALA-GLY dipeptide."""

    # Simulation timing parameters
    dt = 0.125
    nsteps = 128

    # Magnet field
    sys = {'magnet': 16.4}

    # 30 protons in the system
    sys['isotopes'] = ['1H'] * 30

    # Cartesian coordinates of pertinent protons
    inter = {}
    inter['coordinates'] = [
        [6.67, 4.45, 4.03],  # labile
        [6.40, 3.10, 4.83],  # labile
        [7.42, 4.39, 5.52],  # labile
        [4.64, 5.97, 3.40],  # labile
        [4.50, 4.35, 5.28],  # aliphatic
        [6.44, 5.29, 7.63],  # aliphatic
        [5.77, 3.57, 7.58],  # aliphatic
        [4.70, 4.88, 7.79],  # aliphatic
        [5.33, 8.70, 4.21],  # aliphatic
        [4.44, 8.22, 2.75],  # aliphatic
    ]

    # 20 water protons exist, but have no coordinates to
    # prevent direct cross-relaxation from happening
    inter['coordinates'] += [None] * 20

    # Chemical shifts, all water at 4.5 ppm
    inter['zeeman'] = {'scalar': [8.45, 8.45, 8.45, 8.11, 3.73, 0.99, 0.99, 0.99, 3.99, 3.32] + [4.5] * 20}

    # Relaxation theories
    inter['relaxation'] = ['redfield', 't1_t2']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1.2e-10]
    inter['temperature'] = 298

    # Empirical relaxation at 0.1 Hz for water
    inter['r1_rates'] = [0] * 10 + [0.1] * 20
    inter['r2_rates'] = [0] * 10 + [0.1] * 20

    # Basis set, single-spin for water, up to
    # three-spin orders for the molecule
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-1',
        'connectivity': 'full_tensors',
        'prox_level': 3,
        'inter_level': 1,
    }

    # Exchange flux matrix
    inter['chem'] = {}
    inter['chem']['flux_rate'] = np.zeros((30, 30))
    inter['chem']['flux_rate'][0:4, 10:20] = 20
    inter['chem']['flux_rate'][10:20, 0:4] = 20
    inter['chem']['flux_type'] = 'intermolecular'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'nmr')

    # Build the Liouvillian
    H, _ = hamiltonian(spin_system)
    R = relaxation(spin_system)
    K = kinetics(spin_system)
    L = H + 1j * R + 1j * K

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Polarise the water 100%
    Wz = state(spin_system, 'Lz', list(range(10, 20)))
    rho = rho - Wz * (Wz.conj().T @ rho) / sps.linalg.norm(Wz) ** 2 + Wz

    # Get detection states
    H_aliph = [5, 6, 7]
    H_alpha = 4
    HZ_aliph = state(spin_system, 'Lz', H_aliph)
    HZ_alpha = state(spin_system, 'Lz', H_alpha)

    # Time evolution simulation
    result = evolution(spin_system, L, sps.hstack([HZ_aliph, HZ_alpha], format='csc'), rho, dt, nsteps, 'multichannel')

    # Plotting
    time_axis = np.linspace(0, nsteps * dt, nsteps + 1)
    # DIV: 253778d2c6e0c7e8d2af9f
    kfigure()
    scale_figure(np.array([1.00, 0.65]))
    plt.plot(time_axis, np.real(result).T)
    kxlabel('time, seconds')
    plt.xlim([time_axis[0], time_axis[-1]])
    kgrid()
    kylabel('magnetisation, a.u.')
    plt.gca().set_ymargin(0.07)
    klegend([r'CH$_{3}$', r'H$_{\alpha}$'], loc='best')
    plt.show()

    spinach_capture(time_axis=time_axis, result=result)


if __name__ == '__main__':
    relayed_hyperpol()
