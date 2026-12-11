"""
14N quadrupolar relaxation in glycine in liquid state. The
numerical output of Spinach is compared to the analytical
equation from the textbook.

Translated from quad_relaxation_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import basis, create, eeqq2nqi, num2str, relaxation, rlx_nqi, spin, spinach_capture, state


def quad_relaxation_1():
    """Quadrupolar relaxation comparison with textbook."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N']}

    # Spin quantum number and quadrupolar tensor
    s_mult, _, _ = spin(sys['isotopes'][0])
    s_qnum = (s_mult - 1) / 2
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, s_qnum, [0, 0, 0])

    # Relaxation theory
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
    R = relaxation(spin_system)

    # Textbook relaxation rate expressions
    _, gamma, _ = spin(sys['isotopes'][0])
    r1, r2, _, _ = rlx_nqi(s_qnum, 14.1 * gamma, 1.18e6, 0.53, 1e-9)

    # States of interest
    Lz = state(spin_system, ['Lz'], [0])
    Lp = state(spin_system, ['L+'], [0])
    Lz = Lz / np.linalg.norm(Lz.toarray(), 2)
    Lp = Lp / np.linalg.norm(Lp.toarray(), 2)

    # Print the answers
    val = -Lz.conj().T @ R @ Lz
    R1_sp = float(np.real((val.toarray() if hasattr(val, 'toarray') else np.asarray(val)).flat[0]))
    val = -Lp.conj().T @ R @ Lp
    R2_sp = float(np.real((val.toarray() if hasattr(val, 'toarray') else np.asarray(val)).flat[0]))
    print(f'{sys["isotopes"][0]} longitudinal relaxation rate, Spinach:  {num2str(R1_sp)}')
    print(f'{sys["isotopes"][0]} longitudinal relaxation rate, textbook: {num2str(r1)}')
    print(f'{sys["isotopes"][0]} transverse relaxation rate, Spinach:    {num2str(R2_sp)}')
    print(f'{sys["isotopes"][0]} transverse relaxation rate, textbook:   {num2str(r2)}')

    spinach_capture(r1=r1, r2=r2, R=R, R1_sp=R1_sp, R2_sp=R2_sp)


if __name__ == '__main__':
    quad_relaxation_1()
