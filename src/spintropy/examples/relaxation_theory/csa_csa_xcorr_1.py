"""
Complete Bloch-Redfield-Wangsness relaxation superoperator in a system
with two anisotropically shielded nuclei. Spinach relaxation theory mo-
dule automatically accounts for all cross-correlations (CSA-CSA cross-
correlation is present in this case).

Translated from csa_csa_xcorr_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, relaxation, spinach_capture


def csa_csa_xcorr_1():
    """CSA-CSA cross-correlation relaxation superoperator."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '13C']}
    inter = {
        'zeeman': {
            'eigs': [np.array([7, 15, -22]), np.array([11, 18, -29])],
            'euler': [np.array([np.pi / 5, np.pi / 3, np.pi / 11]), np.array([np.pi / 6, np.pi / 7, np.pi / 15])],
        }
    }

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [2e-9]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)
    print(R.toarray() if sps.issparse(R) else np.asarray(R))

    spinach_capture(R=R)


if __name__ == '__main__':
    csa_csa_xcorr_1()
