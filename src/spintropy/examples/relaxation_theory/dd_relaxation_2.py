"""
Complete Bloch-Redfield-Wangsness relaxation superoperator in a system
with dipolar coupling between spins. The dipolar couplings are computed
from Cartesian coordinates of the spins. The result should not depend
on the choice of the rotation angles below.

Translated from dd_relaxation_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, euler2dcm, relaxation, spinach_capture


def dd_relaxation_2():
    """Dipolar relaxation superoperator for a three-spin system."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H']}
    inter = {'zeeman': {'scalar': [1.0, 2.0, 3.0]}}

    # Randomly rotated set of coordinates
    R = euler2dcm([np.pi / 3, np.pi / 4, np.pi / 5])
    inter['coordinates'] = [
        np.array([-0.2230, 0.7893, -0.5721]) @ R,
        np.array([-0.6752, -0.3561, 0.6460]) @ R,
        np.array([0.8982, -0.4333, -0.0739]) @ R,
    ]

    # Relaxation theory parameters
    sys['tols'] = {'rlx_integration': 1e-5}
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [1e-9]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R_sup = relaxation(spin_system)
    print(R_sup.toarray() if sps.issparse(R_sup) else np.asarray(R_sup))

    spinach_capture(R_sup=R_sup)


if __name__ == '__main__':
    dd_relaxation_2()
