"""
Transverse relaxation rate as a function of the applied magnetic
field in a 3-fluorotyrosine labelled protein. The fluorine atom
and its directly bonded carbon are included.

Translated from trosy_fluorine_num.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    basis,
    create,
    g2spinach,
    gparse,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    relaxation,
    spin,
    spinach_capture,
    state,
)


def _scalar(val):
    """Extract a real scalar from a potentially sparse 1x1 matrix product."""
    if hasattr(val, 'toarray'):
        val = val.toarray()
    return float(np.real(np.asarray(val).flat[0]))


def trosy_fluorine_num():
    """Fluorine TROSY relaxation rate vs magnetic field (numerical)."""

    # Read 3-fluorotyrosine DFT calculation
    _, inter_dft = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', '3_fluoro_tyr.log')),
        [['C', '13C'], ['F', '19F']],
        [186.38, 192.97],
    )

    # Extract coordinates and CSAs
    sys = {'isotopes': ['19F', '13C']}
    inter = {'zeeman': {'matrix': [None, None]}}
    inter['zeeman']['matrix'][0] = inter_dft['zeeman']['matrix'][7]
    inter['zeeman']['matrix'][1] = inter_dft['zeeman']['matrix'][6]
    inter['coordinates'] = [None, None]
    inter['coordinates'][0] = inter_dft['coordinates'][7]
    inter['coordinates'][1] = inter_dft['coordinates'][6]

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [25e-9]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Disable startup checks
    sys['disable'] = ['hygiene']

    # Magnetic field grid
    lin_freq = np.linspace(200, 800, 20)
    _, gamma_H, _ = spin('1H')
    B0 = 2 * np.pi * lin_freq * 1e6 / gamma_H

    # Preallocate arrays
    r2c = np.zeros(len(B0))
    r2f = np.zeros(len(B0))
    fleft = np.zeros(len(B0))
    fright = np.zeros(len(B0))
    cleft = np.zeros(len(B0))
    cright = np.zeros(len(B0))

    # Loop over magnetic fields
    for n in range(len(B0)):
        # Set the magnet field
        sys['magnet'] = B0[n]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Relaxation superoperator
        R = relaxation(spin_system)

        # States of interest
        LpF = state(spin_system, ['L+'], [0])
        LpC = state(spin_system, ['L+'], [1])
        LpF = LpF / np.linalg.norm(LpF.toarray(), 2)
        LpC = LpC / np.linalg.norm(LpC.toarray(), 2)
        F_left = state(spin_system, ['L+'], [0]) - 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        F_right = state(spin_system, ['L+'], [0]) + 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        C_left = state(spin_system, ['L+'], [1]) - 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        C_right = state(spin_system, ['L+'], [1]) + 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        F_left = F_left / np.linalg.norm(F_left.toarray(), 2)
        F_right = F_right / np.linalg.norm(F_right.toarray(), 2)
        C_left = C_left / np.linalg.norm(C_left.toarray(), 2)
        C_right = C_right / np.linalg.norm(C_right.toarray(), 2)

        # Relaxation rates (extract scalar from matrix product)
        r2c[n] = _scalar(-LpC.conj().T @ R @ LpC)
        r2f[n] = _scalar(-LpF.conj().T @ R @ LpF)
        fleft[n] = _scalar(-F_left.conj().T @ R @ F_left)
        fright[n] = _scalar(-F_right.conj().T @ R @ F_right)
        cleft[n] = _scalar(-C_left.conj().T @ R @ C_left)
        cright[n] = _scalar(-C_right.conj().T @ R @ C_right)

    # Plotting - Fluorine
    kfigure()
    plt.plot(lin_freq, fleft)
    plt.plot(lin_freq, r2f)
    plt.plot(lin_freq, fright)
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    plt.xlim([lin_freq[0], lin_freq[-1]])
    klegend(
        [
            r'${\hat{F}_{+}} - 2{\hat{F}_{+}}{\hat{C}_{\mathrm{Z}}}$',
            r'${\hat{F}_{+}}$',
            r'${\hat{F}_{+}} + 2{\hat{F}_{+}}{\hat{C}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    # Plotting - Carbon
    kfigure()
    plt.plot(lin_freq, cleft)
    plt.plot(lin_freq, r2c)
    plt.plot(lin_freq, cright)
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    plt.xlim([lin_freq[0], lin_freq[-1]])
    klegend(
        [
            r'${\hat{C}_{+}} - 2{\hat{C}_{+}}{\hat{F}_{\mathrm{Z}}}$',
            r'${\hat{C}_{+}}$',
            r'${\hat{C}_{+}} + 2{\hat{C}_{+}}{\hat{F}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    plt.show()

    spinach_capture(lin_freq=lin_freq, r2c=r2c, r2f=r2f, fleft=fleft, fright=fright, cleft=cleft, cright=cright)


if __name__ == '__main__':
    trosy_fluorine_num()
