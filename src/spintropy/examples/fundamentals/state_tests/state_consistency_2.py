"""
Test of consistency in the projection between spherical
tensor basis set and Zeeman basis set.

Translated from state_consistency_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import basis, create, sphten2zeeman, spinach_capture, state


def state_consistency_2():
    """Cross-formalism state consistency test with basis projection."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 14.1

    # Isotopes
    sys['isotopes'] = ['14N', '235U']

    # No interactions
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}

    # Hilbert space, Zeeman basis
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # A suitably complicated state
    Op = [None, None, None]
    Op[0] = state(spin_system, ['Lz', 'Lx'], [0, 1]) + state(spin_system, ['L+'], [0])

    # Liouville space, Zeeman basis
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # A suitably complicated state
    Op[1] = state(spin_system, ['Lz', 'Lx'], [0, 1]) + state(spin_system, ['L+'], [0])

    # Fold back into Hilbert space
    Op1_dense = Op[1].toarray().flatten() if hasattr(Op[1], 'toarray') else np.asarray(Op[1]).flatten()
    Op[1] = Op1_dense.reshape((24, 24), order='F')

    # Liouville space, IST basis
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # A suitably complicated state
    Op[2] = state(spin_system, ['Lz', 'Lx'], [0, 1]) + state(spin_system, ['L+'], [0])

    # Project into Zeeman basis
    Op[2] = sphten2zeeman(spin_system) @ Op[2]

    # Fold back into Hilbert space
    Op2_dense = Op[2].toarray().flatten() if hasattr(Op[2], 'toarray') else np.asarray(Op[2]).flatten()
    Op[2] = Op2_dense.reshape((24, 24), order='F')

    # Check the results
    if (
        np.linalg.norm(Op[0] - Op[1], 1) > 1e-6
        or np.linalg.norm(Op[1] - Op[2], 1) > 1e-6
        or np.linalg.norm(Op[2] - Op[0], 1) > 1e-6
    ):
        # Complain and bomb out
        raise RuntimeError('State consistency test FAILED.')

    else:
        # Good news to the user
        print('State consistency test PASSED.')

    spinach_capture(Op_1=Op[0], Op_2=Op[1], Op_3=Op[2])


if __name__ == '__main__':
    state_consistency_2()
