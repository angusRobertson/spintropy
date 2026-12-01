"""
A simple TOTAPOL based Cross Effect DNP system. Set to repro-
duce Figure 2a from

          http://dx.doi.org/10.1016/j.jmr.2011.09.047

Intensity differences are due to a different relaxation model
and minor inconsistencies between the stated geometry and the
interaction amplitudes used in the original paper.

Electron rotating frame simulation using Nottingham DNP rela-
xation theory detailed in

          http://dx.doi.org/10.1007/s00723-012-0367-0

Translated from cross_effect_freq_scan_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    crystal,
    dnp_freq_scan,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


@add_citation('Hovav2012', 'Cross effect DNP theory')
@add_citation('Karabanov2012a', 'Cross effect DNP simulation')
def cross_effect_freq_scan_2():
    """Cross effect DNP frequency scan (TOTAPOL, Figure 2a)."""

    # Magnetic field
    sys = {'magnet': 3.4, 'isotopes': ['E', 'E', '1H']}

    # Zeeman interactions
    inter = {
        'zeeman': {'scalar': [2.0023193, 1.9981164, 0.0000000]},
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([12.80, 0.00, 0.00]), np.array([-3.12, 0.00, 3.12])],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['nottingham']
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'zero'
    inter['nott_r1e'] = 1e2
    inter['nott_r2e'] = 1e5
    inter['nott_r1n'] = 0.1
    inter['nott_r2n'] = 1e3
    inter['temperature'] = 10

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E'],
        'mw_pwr': 2 * np.pi * 100e3,
        'mw_frq': 2 * np.pi * np.linspace(-350, 350, int(5e4)) * 1e6,
        'coil': state(spin_system, 'Lz', '1H'),
        'mw_oper': operator(spin_system, 'Lx', 'E'),
        'ez_oper': operator(spin_system, 'Lz', 'E'),
        'orientation': np.array([0, 0, 0]),
        'method': 'lvn-backs',
        'needs': ['aniso_eq'],
        'g_ref': inter['zeeman']['scalar'][0],
    }

    # Steady state simulation
    answer = crystal(spin_system, dnp_freq_scan, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(np.linspace(-350, 350, int(5e4)), np.real(answer))
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kxlabel('Microwave frequency offset, MHz')
    kylabel(r'$S_{\rm{z}}$ expectation value on $^{1}$H')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    cross_effect_freq_scan_2()
