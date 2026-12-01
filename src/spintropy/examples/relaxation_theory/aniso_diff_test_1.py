"""
Relaxation superoperator calculation for a dipole-coupled two-spin
system with an anisotropic rotational diffusion tensor.

Translated from aniso_diff_test_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import basis, create, euler2dcm, relaxation, spin, spinach_capture


def aniso_diff_test_1():
    """Anisotropic diffusion test with dipole-coupled two-spin system."""

    # Magnet field (Tesla)
    sys = {'magnet': 2 * np.pi * 950.33e6 / spin('1H')[1]}

    # Isotopes
    sys['isotopes'] = ['1H', '13C']

    # Chemical shift tensors (ppm)
    inter = {
        'zeeman': {
            'eigs': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])],
            'euler': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])],
        }
    }

    # Cartesian coordinates (Angstrom)
    R = euler2dcm(1, 2, 3)
    inter['coordinates'] = [np.array([1.13, 0.00, 0.00]) @ R, np.array([0.00, 0.00, 0.00])]

    # Scalar couplings (Hz)
    inter['coupling'] = {'scalar': [[None, 145.0], [None, None]]}

    # Diffusion tensor eigenvalues
    D = np.array([2.16e8, 2.35e8, 7.45e8])

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [1.0 / (6 * D)]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)
    print(R.toarray() if hasattr(R, 'toarray') else R)

    spinach_capture(R=R)


if __name__ == '__main__':
    aniso_diff_test_1()
