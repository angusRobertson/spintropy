"""
Magnetic field sweep DNP experiment involving a gadolinium ion,
steady-state polarisation of a 15N nucleus is computed as a
function of the magnetic field offset.

Translated from solid_effect_field_scan_1.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    corzilius@em.uni-frankfurt.de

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


def solid_effect_field_scan_1():
    """Solid effect DNP field scan with Gd ion and 15N nucleus."""

    # Magnetic field
    sys = {'magnet': 9.4509, 'isotopes': ['E8', '15N']}

    # Electron g-tensor
    inter = {'zeeman': {'eigs': [np.array([1.9918, 1.9918, 1.9918]), None], 'euler': [np.array([0, 0, 0]), None]}}

    # Electron ZFS tensor (2x2 nested lists for 2 spins)
    n = 2
    coupling_eigs = [[None] * n for _ in range(n)]
    coupling_eigs[0][0] = 570e6 * np.array([-1 / 3, -1 / 3, 2 / 3])

    coupling_euler = [[None] * n for _ in range(n)]
    coupling_euler[0][0] = np.array([0, 0, 0])

    inter['coupling'] = {'eigs': coupling_eigs, 'euler': coupling_euler}

    # Coordinates (Angstrom)
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([3.00, 0.00, 0.00])]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [[-2, -1, 0, 1, 2]]}

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1e4, 1e1]
    inter['r2_rates'] = [1e7, 1e3]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 40.2

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E8'],
        'mw_pwr': 1e5,
        'mw_frq': -14e8,
        'fields': np.linspace(-0.08, +0.08, 512),
        'coil': state(spin_system, 'Lz', '15N'),
        'mw_oper': operator(spin_system, 'Lx', 'E8'),
        'ez_oper': operator(spin_system, 'Lz', 'E8'),
        'grid': 'rep_2ang_6400pts_sph',
        'method': 'backslash',
        'needs': ['aniso_eq'],
    }

    # Steady state simulation
    spec = powder(spin_system, dnp_field_scan, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(parameters['fields'], np.real(spec))
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kxlabel('Magnetic field offset, Tesla')
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{15}$N')
    plt.show()

    spinach_capture(spec=spec)


if __name__ == '__main__':
    solid_effect_field_scan_1()
