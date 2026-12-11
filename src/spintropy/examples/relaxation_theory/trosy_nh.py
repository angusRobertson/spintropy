"""
Transverse relaxation rate as a function of the applied magnetic
field at a typical amide N-H group in a protein. Rotational cor-
relation time set to 25 ns. Nitrogen CSA parameters from

             http://dx.doi.org/10.1021/ja0016194

Nitrogen-proton bond length from DFT.

Translated from trosy_nh.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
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


@add_citation('Cornilescu2000', 'Protein chemical shielding anisotropies')
def trosy_nh():
    """N-H TROSY relaxation rate vs magnetic field."""

    # Specify coordinates and CSAs
    sys = {'isotopes': ['1H', '15N']}
    inter = {
        'zeeman': {
            'eigs': [np.array([6, 0, -6]), np.array([-108, 62, 46])],
            'euler': [
                np.pi * np.array([0, 0, 0]) / 180,
                np.pi * np.array([0, 0, -19]) / 180,
            ],
        }
    }
    inter['coordinates'] = [np.array([1.04, 0.00, 0.00]), np.array([0.00, 0.00, 0.00])]

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [25e-9]

    # Formalism and approximation
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Disable startup checks
    sys['disable'] = ['hygiene']

    # Magnetic field grid
    lin_freq = np.linspace(200, 1500, 30)
    _, gamma_H, _ = spin('1H')
    B0 = 2 * np.pi * lin_freq * 1e6 / gamma_H

    # Preallocate arrays
    r2c = np.zeros(len(B0))
    r2h = np.zeros(len(B0))
    hleft = np.zeros(len(B0))
    hright = np.zeros(len(B0))
    nleft = np.zeros(len(B0))
    nright = np.zeros(len(B0))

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
        LpN = state(spin_system, ['L+'], [1])
        LpH = LpH / np.linalg.norm(LpH.toarray(), 2)
        LpN = LpN / np.linalg.norm(LpN.toarray(), 2)
        H_left = state(spin_system, ['L+'], [0]) - 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        H_right = state(spin_system, ['L+'], [0]) + 2 * state(spin_system, ['L+', 'Lz'], [0, 1])
        N_left = state(spin_system, ['L+'], [1]) - 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        N_right = state(spin_system, ['L+'], [1]) + 2 * state(spin_system, ['L+', 'Lz'], [1, 0])
        H_left = H_left / np.linalg.norm(H_left.toarray(), 2)
        H_right = H_right / np.linalg.norm(H_right.toarray(), 2)
        N_left = N_left / np.linalg.norm(N_left.toarray(), 2)
        N_right = N_right / np.linalg.norm(N_right.toarray(), 2)

        # Relaxation rates (extract scalar from matrix product)
        r2c[n] = _scalar(-LpN.conj().T @ R @ LpN)
        r2h[n] = _scalar(-LpH.conj().T @ R @ LpH)
        hleft[n] = _scalar(-H_left.conj().T @ R @ H_left)
        hright[n] = _scalar(-H_right.conj().T @ R @ H_right)
        nleft[n] = _scalar(-N_left.conj().T @ R @ N_left)
        nright[n] = _scalar(-N_right.conj().T @ R @ N_right)

    # Plotting - Proton
    kfigure()
    plt.plot(lin_freq, hleft)
    plt.plot(lin_freq, r2h)
    plt.plot(lin_freq, hright)
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    plt.xlim([lin_freq[0], lin_freq[-1]])
    klegend(
        [
            r'${\hat{H}_{+}} - 2{\hat{H}_{+}}{\hat{N}_{\mathrm{Z}}}$',
            r'${\hat{H}_{+}}$',
            r'${\hat{H}_{+}} + 2{\hat{H}_{+}}{\hat{N}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    # Plotting - Nitrogen
    kfigure()
    plt.plot(lin_freq, nleft)
    plt.plot(lin_freq, r2c)
    plt.plot(lin_freq, nright)
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    plt.xlim([lin_freq[0], lin_freq[-1]])
    klegend(
        [
            r'${\hat{N}_{+}} - 2{\hat{N}_{+}}{\hat{H}_{\mathrm{Z}}}$',
            r'${\hat{N}_{+}}$',
            r'${\hat{N}_{+}} + 2{\hat{N}_{+}}{\hat{H}_{\mathrm{Z}}}$',
        ],
        loc='best',
        fontsize=12,
    )

    plt.show()

    spinach_capture(lin_freq=lin_freq, r2c=r2c, r2h=r2h, hleft=hleft, hright=hright, nleft=nleft, nright=nright)


if __name__ == '__main__':
    trosy_nh()
