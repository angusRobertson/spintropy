"""
Longitudinal and transverse relaxation rates in a system
with a significant antisymmetry in the shielding tensor.

Translated from csa_antisymm_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import basis, create, num2str, relaxation, rlx_csa, spinach_capture, state


def csa_antisymm_1():
    """CSA antisymmetry relaxation rate comparison."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['13C']}
    inter = {'zeeman': {'matrix': [np.array([[100, 20, 15], [20, 0, 30], [25, 10, -30]])]}}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [50e-12]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Spinach relaxation rates
    R = relaxation(spin_system)
    Lz = state(spin_system, ['Lz'], [0])
    Lp = state(spin_system, ['L+'], [0])
    numer = Lz.conj().T @ R @ Lz
    numer = numer.toarray() if hasattr(numer, 'toarray') else np.asarray(numer)
    denom = (Lz.conj().T @ Lz).toarray()
    R1Sp = float(np.real(-numer.flat[0] / denom.flat[0]))
    numer = Lp.conj().T @ R @ Lp
    numer = numer.toarray() if hasattr(numer, 'toarray') else np.asarray(numer)
    denom = (Lp.conj().T @ Lp).toarray()
    R2Sp = float(np.real(-numer.flat[0] / denom.flat[0]))

    # Textbook relaxation rates
    R1Book, R2Book = rlx_csa(sys['magnet'], sys['isotopes'][0], inter['zeeman']['matrix'][0], inter['tau_c'][0])

    # Summary
    print(f'R1 rate, Spinach:  {num2str(R1Sp)}')
    print(f'R1 rate, textbook: {num2str(np.real(R1Book))}')
    print(f'R2 rate, Spinach:  {num2str(R2Sp)}')
    print(f'R2 rate, textbook: {num2str(np.real(R2Book))}')

    spinach_capture(R1Sp=R1Sp, R1Book=R1Book, R2Sp=R2Sp, R2Book=R2Book)


if __name__ == '__main__':
    csa_antisymm_1()
