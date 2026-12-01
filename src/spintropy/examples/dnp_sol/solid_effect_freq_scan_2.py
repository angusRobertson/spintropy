"""
A scan through the microwave frequency range in a steady
state DNP experiment for a single 15N labelled urea mole-
cule at a specific orientation and a specific distance
from a single electron.

Laboratory frame DNP simulation is carried out with state
space restriction to four-spin orders and a Weizmann DNP
relaxation superoperator accounting for T1 and T2 and di-
polar relaxation processes. Powder average calculation.

Translated from solid_effect_freq_scan_2.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk
    yonatan.hovav@weizmann.ac.il
    shimon.vega@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    dnp_freq_scan,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


def solid_effect_freq_scan_2():
    """Solid effect DNP frequency scan, powder average, urea molecule."""

    # Magnetic field
    sys = {'magnet': 3.4, 'isotopes': ['E', '15N', '1H', '1H', '15N', '1H', '1H']}

    # Coordinates (Angstrom)
    inter = {
        'coordinates': [
            np.array([0.00000000, 0.00000000, 10.14358975]),
            np.array([-0.07640311, 1.16112702, -0.61556225]),
            np.array([0.08533754, 1.99241453, -0.06489225]),
            np.array([0.38824423, 1.16155815, -1.51333625]),
            np.array([0.07640311, -1.16112702, -0.61556225]),
            np.array([-0.08533754, -1.99241453, -0.06489225]),
            np.array([-0.38824423, -1.16155815, -1.51333625]),
        ]
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 4, 'projections': [[-2, -1, 0, +1, +2]]}

    # Relaxation theory
    inter['relaxation'] = ['weizmann']
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'zero'
    inter['weiz_r1e'] = 1e2
    inter['weiz_r1n'] = 0.1
    inter['weiz_r2e'] = 1e5
    inter['weiz_r2n'] = 1e3
    inter['weiz_r1d'] = 1e-3 * np.ones((7, 7))
    inter['weiz_r2d'] = 1e-3 * np.ones((7, 7))
    inter['temperature'] = 4.2

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E'],
        'mw_pwr': 2 * np.pi * 100e3,
        'mw_frq': 2 * np.pi * np.concatenate([np.linspace(144.0, 145.5, 100), np.linspace(14.0, 15.5, 100)]) * 1e6,
        'coil': sps.hstack([state(spin_system, 'Lz', '1H'), state(spin_system, 'Lz', '15N')], format='csc'),
        'mw_oper': operator(spin_system, 'Lx', 'E'),
        'ez_oper': operator(spin_system, 'Lz', 'E'),
        'grid': 'rep_2ang_100pts_sph',
        'method': 'lvn-backs',
        'needs': ['aniso_eq'],
        'g_ref': spin_system['tols']['freeg'],
    }

    # Steady state simulation
    answer = powder(spin_system, dnp_freq_scan, parameters, 'esr')

    # Plotting
    fig = kfigure()
    axes = fig.subplots(2, 2)
    scale_figure(np.array([1.75, 1.75]))

    # 1H response, 144.0 to 145.5 MHz
    axes[0, 0].plot(np.linspace(144.0, 145.5, 100), np.real(answer[0:100, 0]))
    kxlabel('Microwave frequency, MHz', ax=axes[0, 0])
    kgrid(axes[0, 0])
    axes[0, 0].set_xmargin(0.0)
    axes[0, 0].set_ymargin(0.0)
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{1}$H', ax=axes[0, 0])

    # 1H response, 14.0 to 15.5 MHz
    axes[0, 1].plot(np.linspace(14.0, 15.5, 100), np.real(answer[100:200, 0]))
    kxlabel('Microwave frequency, MHz', ax=axes[0, 1])
    kgrid(axes[0, 1])
    axes[0, 1].set_xmargin(0.0)
    axes[0, 1].set_ymargin(0.0)
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{1}$H', ax=axes[0, 1])

    # 15N response, 144.0 to 145.5 MHz
    axes[1, 0].plot(np.linspace(144.0, 145.5, 100), np.real(answer[0:100, 1]))
    kxlabel('Microwave frequency, MHz', ax=axes[1, 0])
    kgrid(axes[1, 0])
    axes[1, 0].set_xmargin(0.0)
    axes[1, 0].set_ymargin(0.0)
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{15}$N', ax=axes[1, 0])

    # 15N response, 14.0 to 15.5 MHz
    axes[1, 1].plot(np.linspace(14.0, 15.5, 100), np.real(answer[100:200, 1]))
    kxlabel('Microwave frequency, MHz', ax=axes[1, 1])
    kgrid(axes[1, 1])
    axes[1, 1].set_xmargin(0.0)
    axes[1, 1].set_ymargin(0.0)
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{15}$N', ax=axes[1, 1])

    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    solid_effect_freq_scan_2()
