"""
Pseudocontact shift and Curie relaxation on a proton due to
the presence of a point magnetic susceptibility centre.

Translated from simple_pcs_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import basis, create, num2str, relaxation, spinach_capture, state


def simple_pcs_1():
    """Pseudocontact shift and Curie relaxation from a point susceptibility centre."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H']}

    # Diamagnetic shifts and coordinates
    inter = {'zeeman': {'scalar': [2.0]}, 'coordinates': [np.array([0.0, 0.0, 0.0])]}

    # Magnetic susceptibility
    inter['suscept'] = {
        'chi': [np.array([[0.0883, -0.0904, 0.0822], [-0.0904, -0.1011, -0.0149], [0.0822, -0.0149, 0.0128]])],
        'xyz': [np.array([10.0, 2.5, 3.9])],
    }

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [10e-12]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Spinach relaxation rates
    R = relaxation(spin_system)
    Lz = state(spin_system, 'Lz', '1H')
    Lp = state(spin_system, 'L+', '1H')
    numer = Lz.conj().T @ R @ Lz
    numer = numer.toarray() if hasattr(numer, 'toarray') else np.asarray(numer)
    denom = (Lz.conj().T @ Lz).toarray()
    R1Sp = float(np.real(-numer.flat[0] / denom.flat[0]))
    numer = Lp.conj().T @ R @ Lp
    numer = numer.toarray() if hasattr(numer, 'toarray') else np.asarray(numer)
    denom = (Lp.conj().T @ Lp).toarray()
    R2Sp = float(np.real(-numer.flat[0] / denom.flat[0]))

    # Summary
    print('R1 rate, Spinach: ' + num2str(R1Sp))
    print('R2 rate, Spinach: ' + num2str(R2Sp))

    spinach_capture(R1Sp=R1Sp, R2Sp=R2Sp)


if __name__ == '__main__':
    simple_pcs_1()
