"""
Long-lived spin states in the napthalenetetrone molecule.
(4 protons, 256-dimensional Liouville space). The relaxation
superoperator accounts for every dipolar coupling and every
CSA tensor in the system.

Translated from decoherence_naphthalenetetrone.m

Calculation time: seconds

MATLAB implementation author(s):

    hannah.hogben@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse import eye as speye
from scipy.sparse.linalg import eigs

from spintropy import basis, create, g2spinach, gparse, relaxation, spinach_capture
from spintropy.demodata import demodata_path


def decoherence_naphthalenetetrone():
    """Long-lived spin states in napthalenetetrone."""

    # Read the spin system (coordinates, chemical shifts,
    # J-couplings and CSAs) from a vacuum DFT calculation
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'napthalenetetrone.log')), [['H', '1H']], [31.8], []
    )

    # Set magnet field to 1.0 Tesla
    sys['magnet'] = 1.0

    # Tighten up the tolerances
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5}

    # Set relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [100e-12]

    # Use complete basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Build the relaxation superoperator
    R = relaxation(spin_system)

    # List twenty smallest magnitude eigenvalues
    print('Twenty smallest relaxation rates, Hz:')
    n = R.shape[0]
    eigenvalues = eigs(R - speye(n), k=20, which='SM', return_eigenvectors=False) + 1

    # List them in ascending magnitude of the eigenvalue of R - I
    eigenvalues = eigenvalues[np.argsort(np.abs(eigenvalues - 1), kind='stable')]
    print(eigenvalues)

    spinach_capture(R=R)


if __name__ == '__main__':
    decoherence_naphthalenetetrone()
