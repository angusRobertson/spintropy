"""
Singlet relaxation rate for the two triple bond carbons
in cis-dimethylbut-2-ynedioate. Magnetic parameters com-
puted with DFT.

Translated from carbon_singlet.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, num2str, relaxation, singlet, spinach_capture, state


def carbon_singlet():
    """Singlet relaxation rate for two triple bond carbons."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['13C', '13C']}
    inter = {
        'zeeman': {
            'matrix': [
                np.array([[29.13, 0.00, 0.00], [0.00, 253.00, -5.64], [0.00, -35.61, 38.78]]),
                np.array([[29.13, 0.00, 0.00], [0.00, 253.00, 5.64], [0.00, 35.61, 38.78]]),
            ]
        }
    }
    inter['coordinates'] = [np.array([0.000, 0.609, 0.298]), np.array([0.000, -0.609, 0.298])]

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [100e-12]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation superoperator accuracy
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Helper: densify a vector for norm computation
    def densify(v):
        return v.toarray() if sps.issparse(v) else np.asarray(v)

    # Helper: extract a real scalar from a bilinear form a'*M*b
    def bilinear(a, M, b):
        result = a.conj().T @ M @ b
        if sps.issparse(result):
            result = result.toarray()
        return float(np.real(np.asarray(result).item()))

    # Action on longitudinal magnetization
    Sz = state(spin_system, ['Lz'], [0])
    Sz = Sz / np.linalg.norm(densify(Sz), 2)
    val = bilinear(Sz, R, Sz)
    print('<Sz|R|Sz> matrix element: ' + num2str(val))

    # Action on a singlet state
    S = singlet(spin_system, 0, 1)
    S = S / np.linalg.norm(densify(S), 2)
    val = bilinear(S, R, S)
    print('<singlet|R|singlet> matrix element: ' + num2str(val))

    spinach_capture(R=R, Sz=Sz, S=S)


if __name__ == '__main__':
    carbon_singlet()
