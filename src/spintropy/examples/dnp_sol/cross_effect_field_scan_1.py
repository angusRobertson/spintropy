"""
Magnetic field sweep cross effect DNP experiment - steady-state proton
magnetisation under microwave irradiation as a function of the applied
magnetic field. A powder average calculation.

Translated from cross_effect_field_scan_1.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    dnp_field_scan,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    powder,
    spinach_capture,
    state,
)


def cross_effect_field_scan_1():
    """Cross effect DNP field scan with powder averaging."""

    # Magnetic field
    sys = {'magnet': 18.78, 'isotopes': ['E', 'E', '14N', '1H']}

    # Electron g-tensors
    inter = {
        'zeeman': {
            'eigs': [np.array([2.0085, 2.00605, 2.00215]), np.array([2.00319, 2.00319, 2.00258]), None, None],
            'euler': [
                np.array([np.pi / 2, np.pi / 3, np.pi / 4]),
                np.array([np.pi / 5, np.pi / 6, np.pi / 7]),
                None,
                None,
            ],
        }
    }

    # 14N quadrupolar tensor and couplings (4x4 nested lists for 4 spins)
    n = 4
    coupling_eigs = [[None] * n for _ in range(n)]
    coupling_eigs[2][2] = np.array([-1e6, -1e6, 2e6])
    coupling_eigs[0][2] = np.array([17.4e6, 17.6e6, 102e6])

    coupling_euler = [[None] * n for _ in range(n)]
    coupling_euler[2][2] = np.array([0, 0, 0])
    coupling_euler[0][2] = np.array([0, 0, 0])

    coupling_scalar = [[None] * n for _ in range(n)]
    coupling_scalar[0][1] = 2 * (-73e6)

    inter['coupling'] = {'eigs': coupling_eigs, 'euler': coupling_euler, 'scalar': coupling_scalar}

    # Coordinates (Angstrom)
    inter['coordinates'] = [
        np.array([0.00, 0.00, 0.00]),
        np.array([12.80, 0.00, 0.00]),
        np.array([]),  # 14N hyperfine specified above
        np.array([5.0, 6.0, 7.0]),
    ]

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1e5, 1e5, 1e4, 1e3]
    inter['r2_rates'] = [1e7, 1e7, 1e5, 1e4]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 10

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'mw_pwr': 10e6,
        'mw_frq': 0,
        'spins': ['E'],
        'fields': np.linspace(-0.08, 0.04, 256),
        'coil': state(spin_system, 'Lz', '1H'),
        'mw_oper': operator(spin_system, 'Lx', 'E') / 2,
        'ez_oper': operator(spin_system, 'Lz', 'E'),
        'grid': 'rep_2ang_1600pts_sph',
        'method': 'backslash',
        'needs': ['aniso_eq'],
    }

    # Steady state simulation
    answer = powder(spin_system, dnp_field_scan, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(parameters['fields'], np.real(answer))
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kxlabel('Magnetic field offset, Tesla')
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{1}$H')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    cross_effect_field_scan_1()
