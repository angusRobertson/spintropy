"""
Relaxation superoperator calculation for an anisotropically shielded
two-spin system with an anisotropic rotational diffusion tensor.

Translated from aniso_diff_test_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import basis, create, relaxation, spin, spinach_capture


def aniso_diff_test_2():
    """Anisotropic diffusion test with shielded two-spin system."""

    # Magnet field (Tesla)
    sys = {'magnet': 2 * np.pi * 950.33e6 / spin('1H')[1]}

    # Isotopes
    sys['isotopes'] = ['1H', '13C']

    # Chemical shift tensors (ppm)
    inter = {
        'zeeman': {
            'eigs': [np.array([10.0, 20.0, 30.0]), np.array([40.0, 50.0, 60.0])],
            'euler': [np.array([0.0, np.pi / 4, 0.0]), np.array([0.0, np.pi / 4, 0.0])],
        }
    }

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
    aniso_diff_test_2()
