"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Steady state DNP simulation for a powder.

Translated from cross_effect_mas_powder.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, basis, create, masdnp, num2str, spinach_capture, state


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def cross_effect_mas_powder():
    """Cross effect MAS DNP steady state simulation for a powder."""

    # Magnet field
    sys = {'magnet': 9.394, 'isotopes': ['E', 'E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([0.00, 0.00, 0.00]),
            ],
            'euler': [
                np.array([0.00, 0.00, 0.00]),
                np.pi * np.array([107, 108, 124]) / 180,
                np.array([0.00, 0.00, 0.00]),
            ],
        },
        'coupling': {},
    }

    # Coupling tensors (3x3 nested lists for 3 spins)
    n = 3
    coupling_eigs = [[None] * n for _ in range(n)]
    coupling_eigs[0][1] = np.array([23.0e6, -11.5e6, -11.5e6])
    coupling_eigs[0][2] = np.array([1.5e6, -0.75e6, -0.75e6])
    inter['coupling']['eigs'] = coupling_eigs

    coupling_euler = [[None] * n for _ in range(n)]
    coupling_euler[0][1] = np.pi * np.array([0.00, 135, 0.00]) / 180
    coupling_euler[0][2] = np.array([0.00, 0.00, 0.00])
    inter['coupling']['euler'] = coupling_euler

    # Relaxation parameters
    inter['relaxation'] = ['nottingham']
    inter['nott_r1e'] = 1 / 0.3e-3
    inter['nott_r1n'] = 1 / 4.0
    inter['nott_r2e'] = 1 / 1.0e-6
    inter['nott_r2n'] = 1 / 0.2e-3
    inter['temperature'] = 100
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'spins': ['E'],
        'rate': 12.5e3,
        'axis': np.array([np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]),
        'max_rank': 800,
        'mw_pwr': 2 * np.pi * 0.85e6,
        'mw_frq': -263.366e9,
        'mw_time': 1.0,
        'grid': 'rep_2ang_100pts_sph',
        'coil': state(spin_system, 'Lz', '1H'),
        'verbose': 0,
    }

    # Run the MAS DNP simulation
    answer = masdnp(spin_system, parameters)
    print('Steady state DNP enhancement: ' + num2str(np.asarray(answer).reshape(-1)))

    spinach_capture(answer=answer)


if __name__ == '__main__':
    cross_effect_mas_powder()
