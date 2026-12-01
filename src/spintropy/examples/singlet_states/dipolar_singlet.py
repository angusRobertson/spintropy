"""
A demonstration that the two-spin singlet state is immune
to dipolar relaxation. Full Redfield superoperator for
dipolar relaxation in liquid state is computed and the
norm of its action on a singlet state is printed to the
console.

Translated from dipolar_singlet.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, num2str, relaxation, singlet, spinach_capture


def dipolar_singlet():
    """Two-spin singlet state is immune to dipolar relaxation."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.6, 0.7])]}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [5e-9]

    # Relaxation superoperator accuracy
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5, 'prox_cutoff': 4.0}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Action on a singlet state
    S = singlet(spin_system, 0, 1)
    S = S / np.linalg.norm(S.toarray(), 2)
    RS = R @ S
    if sps.issparse(RS):
        RS = RS.toarray()
    print(f'Norm of R|S>: {num2str(np.linalg.norm(RS))}')

    spinach_capture(R=R, S=S)


if __name__ == '__main__':
    dipolar_singlet()
