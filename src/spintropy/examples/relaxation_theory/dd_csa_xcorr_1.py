"""
Complete Bloch-Redfield-Wangsness relaxation superoperator in a system
with two anisotropically shielded nuclei with a dipolar coupling betwe-
en them. Spinach relaxation theory module automatically accounts for all
cross-correlations (CSA-CSA and DD-CSA cross-correlations are both pre-
sent in this case). Dipolar couplings are computed from Cartesian coor-
dinates of the two spins.

Translated from dd_csa_xcorr_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, relaxation, spinach_capture


def dd_csa_xcorr_1():
    """DD-CSA cross-correlation relaxation superoperator."""

    # Spin system
    sys = {'isotopes': ['1H', '13C']}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Interactions
    sys['magnet'] = 14.1
    inter = {
        'zeeman': {
            'eigs': [np.array([7, 15, -22]), np.array([11, 18, -29])],
            'euler': [np.array([np.pi / 3, np.pi / 4, np.pi / 5]), np.array([np.pi / 6, np.pi / 7, np.pi / 8])],
        }
    }
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.02])]

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [1e-9]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)
    print(R.toarray() if sps.issparse(R) else np.asarray(R))

    spinach_capture(R=R)


if __name__ == '__main__':
    dd_csa_xcorr_1()
