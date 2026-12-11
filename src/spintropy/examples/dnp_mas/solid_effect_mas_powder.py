"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Steady state DNP simulation for a powder.

Translated from solid_effect_mas_powder.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, basis, create, masdnp, spinach_capture, state


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def solid_effect_mas_powder():
    """Solid effect MAS DNP steady state simulation for a powder."""

    # Magnet field
    sys = {'magnet': 9.403, 'isotopes': ['E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00614, 2.00194, 2.00988]), np.array([0.00, 0.00, 0.00])],
            'euler': [np.pi * np.array([253.6, 105.1, 123.8]) / 180, np.array([0.00, 0.00, 0.00])],
        },
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 3.00])],
    }

    # Relaxation parameters
    inter['relaxation'] = ['weizmann']
    inter['weiz_r1e'] = 1 / 0.3e-3
    inter['weiz_r1n'] = 1 / 4.0
    inter['weiz_r2e'] = 1 / 1.0e-6
    inter['weiz_r2n'] = 1 / 0.2e-3
    inter['weiz_r1d'] = np.zeros((2, 2))
    inter['weiz_r2d'] = np.zeros((2, 2))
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

    # Stack generation parameters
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
    print(f'Steady state DNP enhancement: {answer}')

    spinach_capture(answer=answer)


if __name__ == '__main__':
    solid_effect_mas_powder()
