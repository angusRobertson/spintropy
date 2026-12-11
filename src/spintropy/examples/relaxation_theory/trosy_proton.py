"""
Transverse relaxation rate as a function of the applied magnetic field
at the C-H group in position 3 of the aromatic ring of tyrosine.

Translated from trosy_proton.m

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


def trosy_proton():
    """Proton TROSY relaxation rate vs magnetic field."""

    # Read 3-fluorotyrosine DFT calculation
    _, inter_dft = g2spinach(
        gparse(demodata_path('gaussian', 'amino_acids', 'tyr.log')), [['C', '13C'], ['H', '1H']], [186.38, 33.44]
    )

    # Extract coordinates and CSAs
    sys = {'isotopes': ['1H', '13C']}
    inter = {'zeeman': {'matrix': [None, None]}}
    inter['zeeman']['matrix'][0] = inter_dft['zeeman']['matrix'][9]
    inter['zeeman']['matrix'][1] = inter_dft['zeeman']['matrix'][4]
    inter['coordinates'] = [None, None]
    inter['coordinates'][0] = inter_dft['coordinates'][9]
    inter['coordinates'][1] = inter_dft['coordinates'][4]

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
    r2h = np.zeros(len(B0))
    hleft = np.zeros(len(B0))
    hright = np.zeros(len(B0))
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
        LpH = state(spin_system, ['L+'], [0])
        LpC = state(spin_system, ['L+'], [1])
        LpH = LpH / np.linalg.norm(LpH.toarray(), 2)
        LpC = LpC / np.linalg.norm(LpC.toarray(), 2)
        H_left = state(spin_system, ['L+'], [0]) - 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        H_right = state(spin_system, ['L+'], [0]) + 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        C_left = state(spin_system, ['L+'], [1]) - 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        C_right = state(spin_system, ['L+'], [1]) + 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        H_left = H_left / np.linalg.norm(H_left.toarray(), 2)
        H_right = H_right / np.linalg.norm(H_right.toarray(), 2)
        C_left = C_left / np.linalg.norm(C_left.toarray(), 2)
        C_right = C_right / np.linalg.norm(C_right.toarray(), 2)

        # Relaxation rates (extract scalar from matrix product)
        r2c[n] = _scalar(-LpC.conj().T @ R @ LpC)
        r2h[n] = _scalar(-LpH.conj().T @ R @ LpH)
        hleft[n] = _scalar(-H_left.conj().T @ R @ H_left)
        hright[n] = _scalar(-H_right.conj().T @ R @ H_right)
        cleft[n] = _scalar(-C_left.conj().T @ R @ C_left)
        cright[n] = _scalar(-C_right.conj().T @ R @ C_right)

    # Plotting - Proton
    kfigure()
    plt.plot(lin_freq, hleft)
    plt.plot(lin_freq, r2h)
    plt.plot(lin_freq, hright)
    plt.ylim([0, 160])
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    klegend(
        [
            r'${\hat{H}_{+}} - 2{\hat{H}_{+}}{\hat{C}_{\mathrm{Z}}}$',
            r'${\hat{H}_{+}}$',
            r'${\hat{H}_{+}} + 2{\hat{H}_{+}}{\hat{C}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    # Plotting - Carbon
    kfigure()
    plt.plot(lin_freq, cleft)
    plt.plot(lin_freq, r2c)
    plt.plot(lin_freq, cright)
    plt.ylim([0, 400])
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    klegend(
        [
            r'${\hat{C}_{+}} - 2{\hat{C}_{+}}{\hat{H}_{\mathrm{Z}}}$',
            r'${\hat{C}_{+}}$',
            r'${\hat{C}_{+}} + 2{\hat{C}_{+}}{\hat{H}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    plt.show()

    spinach_capture(lin_freq=lin_freq, r2c=r2c, r2h=r2h, hleft=hleft, hright=hright, cleft=cleft, cright=cright)


if __name__ == '__main__':
    trosy_proton()
