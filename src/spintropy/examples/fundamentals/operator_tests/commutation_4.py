"""
Commutators of simple operators and superoperators. The test
calculation is performed three times in the three formalisms
supported by Spinach.

Translated from commutation_4.m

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


def commutation_4():
    """Cross-formalism commutation test for central transition operators."""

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
    answer = np.zeros((3, 3), dtype=complex)

    # Run the tests
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)
        CTx = operator(spin_system, 'CTx', '235U')
        CTy = operator(spin_system, 'CTy', '235U')
        CTz = operator(spin_system, 'CTz', '235U')
        CTp = operator(spin_system, 'CT+', '235U')
        CTm = operator(spin_system, 'CT-', '235U')

        # Compute Frobenius norms of commutation relation residuals
        if sparse.issparse(CTz):
            answer[0, n] = spnorm(CTz @ CTp - CTp @ CTz - CTp, 'fro')
            answer[1, n] = spnorm(CTz @ CTm - CTm @ CTz + CTm, 'fro')
            answer[2, n] = spnorm(CTx @ CTy - CTy @ CTx - 1j * CTz, 'fro')
        else:
            answer[0, n] = np.linalg.norm(CTz @ CTp - CTp @ CTz - CTp, 'fro')
            answer[1, n] = np.linalg.norm(CTz @ CTm - CTm @ CTz + CTm, 'fro')
            answer[2, n] = np.linalg.norm(CTx @ CTy - CTy @ CTx - 1j * CTz, 'fro')

    # Report the outcome
    if np.linalg.norm(answer, 'fro') < 1e-6:
        print('Cross-formalism commutation test PASSED.')
    else:
        raise RuntimeError('Cross-formalism commutation test FAILED.')

    spinach_capture(CTx=CTx, CTy=CTy, CTz=CTz, CTp=CTp, CTm=CTm)


if __name__ == '__main__':
    commutation_4()
