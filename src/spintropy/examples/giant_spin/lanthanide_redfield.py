"""
Relaxation rate of Gd(III) as a function of zero-field splitting,
computed using Redfield theory. The correlation time (1 fs) refers
to vibrational dynamics of the ligand cage.

Translated from lanthanide_redfield.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, icm2hz, kfigure, kgrid, kxlabel, kylabel, relaxation, spinach_capture, state


def lanthanide_redfield():
    """Relaxation rate of Gd(III) as a function of ZFS via Redfield theory."""

    # Spin system properties
    sys = {}
    sys['isotopes'] = ['E8']
    inter = {}
    inter['zeeman'] = {'scalar': [1.9918]}

    # Magnet field
    sys['magnet'] = 9.40

    # Relaxation parameters
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [1e-15]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Linearly spaced B20 in cm^-1
    b20 = np.linspace(0.1, 10, 10)

    # Preallocate relaxation time arrays
    T1 = np.zeros(len(b20))
    T2 = np.zeros(len(b20))

    # Loop over B20 values
    for n in range(len(b20)):
        # Giant spin Hamiltonian parameters
        inter['giant'] = {}
        inter['giant']['coeff'] = [[[0, 0, 0], [0, 0, icm2hz(b20[n]), 0, 0]]]
        inter['giant']['euler'] = [[[0, 0, 0], [0, 0, 0]]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Relaxation superoperator
        R = relaxation(spin_system)

        # Longitudinal and transverse relaxation rates
        Lp = state(spin_system, 'L+', 'E8')
        Lz = state(spin_system, 'Lz', 'E8')
        result = Lz.conj().T @ R @ Lz
        if hasattr(result, 'toarray'):
            numer_T1 = result.toarray().item()
        else:
            numer_T1 = np.asarray(result).item()
        result = Lz.conj().T @ Lz
        if hasattr(result, 'toarray'):
            denom_T1 = result.toarray().item()
        else:
            denom_T1 = np.asarray(result).item()
        T1[n] = np.real(-1.0 / (numer_T1 / denom_T1))
        result = Lp.conj().T @ R @ Lp
        if hasattr(result, 'toarray'):
            numer_T2 = result.toarray().item()
        else:
            numer_T2 = np.asarray(result).item()
        result = Lp.conj().T @ Lp
        if hasattr(result, 'toarray'):
            denom_T2 = result.toarray().item()
        else:
            denom_T2 = np.asarray(result).item()
        T2[n] = np.real(-1.0 / (numer_T2 / denom_T2))

    # Do the plotting
    kfigure()
    plt.plot(b20, np.real(T1), 'o')
    plt.plot(b20, np.real(T2), 'o')
    plt.yscale('log')
    kgrid()
    kxlabel('ZFS $B_{2}^{0} (cm^{-1})$')
    kylabel('Relaxation time, seconds')

    # Tight on the data across, padded up and down
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(b20=b20, T1=T1, T2=T2)


if __name__ == '__main__':
    lanthanide_redfield()
