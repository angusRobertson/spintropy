"""
Commutators of simple operators and superoperators. The test
calculation is performed three times in the three formalisms
supported by Spinach.

Translated from commutation_3.m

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


def commutation_3():
    """Cross-formalism commutation test for a 1H-235U two-spin system."""

    # System specification
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '235U']

    inter = {}
    inter['zeeman'] = {'scalar': [2.5, 1.0]}
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][0] = 10

    # Preallocate the answer
    answer = np.zeros((7, 3), dtype=complex)

    # Run the tests
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)
        Up = operator(spin_system, 'L+', '235U')
        Um = operator(spin_system, 'L-', '235U')
        Ux = operator(spin_system, 'Lx', '235U')
        Uy = operator(spin_system, 'Ly', '235U')
        Uz = operator(spin_system, 'Lz', '235U')
        HpUp = operator(spin_system, ['L+', 'L+'], [0, 1])
        HmUm = operator(spin_system, ['L-', 'L-'], [0, 1])
        Hz = operator(spin_system, 'Lz', '1H')

        # Compute Frobenius norms of commutation relation residuals
        if sparse.issparse(Uz):
            answer[0, n] = spnorm(Uz @ Up - Up @ Uz - Up, 'fro')
            answer[1, n] = spnorm(Uz @ Um - Um @ Uz + Um, 'fro')
            answer[2, n] = spnorm(Ux @ Uy - Uy @ Ux - 1j * Uz, 'fro')
            answer[3, n] = spnorm(Uz @ HpUp - HpUp @ Uz - HpUp, 'fro')
            answer[4, n] = spnorm(Hz @ HpUp - HpUp @ Hz - HpUp, 'fro')
            answer[5, n] = spnorm(Uz @ HmUm - HmUm @ Uz + HmUm, 'fro')
            answer[6, n] = spnorm(Hz @ HmUm - HmUm @ Hz + HmUm, 'fro')
        else:
            answer[0, n] = np.linalg.norm(Uz @ Up - Up @ Uz - Up, 'fro')
            answer[1, n] = np.linalg.norm(Uz @ Um - Um @ Uz + Um, 'fro')
            answer[2, n] = np.linalg.norm(Ux @ Uy - Uy @ Ux - 1j * Uz, 'fro')
            answer[3, n] = np.linalg.norm(Uz @ HpUp - HpUp @ Uz - HpUp, 'fro')
            answer[4, n] = np.linalg.norm(Hz @ HpUp - HpUp @ Hz - HpUp, 'fro')
            answer[5, n] = np.linalg.norm(Uz @ HmUm - HmUm @ Uz + HmUm, 'fro')
            answer[6, n] = np.linalg.norm(Hz @ HmUm - HmUm @ Hz + HmUm, 'fro')

    # Report the outcome
    if np.linalg.norm(answer, 'fro') < 1e-6:
        print('Cross-formalism commutation test PASSED.')
    else:
        raise RuntimeError('Cross-formalism commutation test FAILED.')

    spinach_capture(Up=Up, Um=Um, Ux=Ux, Uy=Uy, Uz=Uz, HpUp=HpUp, HmUm=HmUm, Hz=Hz)


if __name__ == '__main__':
    commutation_3()
