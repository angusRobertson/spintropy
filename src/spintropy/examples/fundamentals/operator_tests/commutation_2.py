"""
Commutators of simple operators and superoperators. The test
calculation is performed three times in the three formalisms
supported by Spinach.

Translated from commutation_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import norm as spnorm

from spintropy import basis, create, operator, spinach_capture


def commutation_2():
    """Cross-formalism commutation test for a single 235U spin."""

    # System specification
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['235U']

    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Preallocate the answer
    answer = np.zeros((3, 3), dtype=complex)

    # Run the tests
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)
        Lp = operator(spin_system, 'L+', '235U')
        Lm = operator(spin_system, 'L-', '235U')
        Lx = operator(spin_system, 'Lx', '235U')
        Ly = operator(spin_system, 'Ly', '235U')
        Lz = operator(spin_system, 'Lz', '235U')

        # Compute Frobenius norms of commutation relation residuals
        if sparse.issparse(Lz):
            answer[0, n] = spnorm(Lz @ Lp - Lp @ Lz - Lp, 'fro')
            answer[1, n] = spnorm(Lz @ Lm - Lm @ Lz + Lm, 'fro')
            answer[2, n] = spnorm(Lx @ Ly - Ly @ Lx - 1j * Lz, 'fro')
        else:
            answer[0, n] = np.linalg.norm(Lz @ Lp - Lp @ Lz - Lp, 'fro')
            answer[1, n] = np.linalg.norm(Lz @ Lm - Lm @ Lz + Lm, 'fro')
            answer[2, n] = np.linalg.norm(Lx @ Ly - Ly @ Lx - 1j * Lz, 'fro')

    # Report the outcome
    if np.linalg.norm(answer, 'fro') < 1e-6:
        print('Cross-formalism commutation test PASSED.')
    else:
        raise RuntimeError('Cross-formalism commutation test FAILED.')

    spinach_capture(Lp=Lp, Lm=Lm, Lx=Lx, Ly=Ly, Lz=Lz)


if __name__ == '__main__':
    commutation_2()
