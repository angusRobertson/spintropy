"""
A demonstration that long-lived states exist that are immune
not only to dipolar and CSA, but also to quadrupolar relaxati-
on in certain circumstances. Full Redfield superoperator for
dipolar and quadrupolar relaxation in liquid state is compu-
ted and diagonalized.

Translated from warren_singlet.m

Calculation time: seconds

MATLAB implementation author(s):

    wwarren@duke.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import eigvals

from spintropy import basis, create, eeqq2nqi, relaxation, spinach_capture


def warren_singlet():
    """Long-lived states immune to quadrupolar relaxation."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N', '14N']}
    inter = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.6, 0.8, 1.0])]}

    # Quadrupolar coupling tensors
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.25e6, 0.25, 1, [0, 0, 0])
    inter['coupling']['matrix'][1][1] = eeqq2nqi(1.25e6, 0.25, 1, [0, 0, 0])

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [5e-9]

    # Relaxation superoperator accuracy
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Diagonalize and print sorted eigenvalues
    R_dense = R.toarray() if sps.issparse(R) else np.asarray(R)
    eigenvalues = np.sort(np.real(eigvals(R_dense)))
    print(eigenvalues)

    spinach_capture(R=R)


if __name__ == '__main__':
    warren_singlet()
