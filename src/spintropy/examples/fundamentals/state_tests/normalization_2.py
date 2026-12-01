"""
Internal consistency test for the state vectors and matrices.
Checks that the inner products are consistent between the for-
malisms supported by Spinach. Output should be a 6x3 matrix
with identical columns.

Translated from normalization_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import basis, create, spinach_capture, state


def normalization_2():
    """Cross-formalism state norm test."""

    # System specification
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '235U']

    inter = {}
    inter['zeeman'] = {'scalar': [2.5, 1.0]}
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][0] = 10
    spin_system = create(sys, inter)

    # Preallocate the answer
    norms = np.zeros((6, 3), dtype=complex)

    # Get the norms
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = basis(spin_system, bas)
        Ux = state(spin_system, 'Lx', '235U')
        Uy = state(spin_system, 'Ly', '235U')
        Uz = state(spin_system, 'Lz', '235U')
        Hx = state(spin_system, 'Lx', '1H')
        Hy = state(spin_system, 'Ly', '1H')
        Hz = state(spin_system, 'Lz', '1H')

        # Convert to dense for trace computation
        Ux_d = Ux.toarray() if sparse.issparse(Ux) else np.asarray(Ux)
        Uy_d = Uy.toarray() if sparse.issparse(Uy) else np.asarray(Uy)
        Uz_d = Uz.toarray() if sparse.issparse(Uz) else np.asarray(Uz)
        Hx_d = Hx.toarray() if sparse.issparse(Hx) else np.asarray(Hx)
        Hy_d = Hy.toarray() if sparse.issparse(Hy) else np.asarray(Hy)
        Hz_d = Hz.toarray() if sparse.issparse(Hz) else np.asarray(Hz)

        norms[0, n] = np.trace(Ux_d.conj().T @ Ux_d)
        norms[1, n] = np.trace(Uy_d.conj().T @ Uy_d)
        norms[2, n] = np.trace(Uz_d.conj().T @ Uz_d)
        norms[3, n] = np.trace(Hx_d.conj().T @ Hx_d)
        norms[4, n] = np.trace(Hy_d.conj().T @ Hy_d)
        norms[5, n] = np.trace(Hz_d.conj().T @ Hz_d)

    # Run the tests
    mult_factor = np.prod(spin_system['comp']['mults'])
    if (
        np.linalg.norm(norms[:, 0] - norms[:, 1], 1) > 1e-6
        or np.linalg.norm(norms[:, 0] - mult_factor * norms[:, 2], 1) > 1e-6
    ):
        raise RuntimeError('Cross-formalism state norm test FAILED.')
    else:
        print('Cross-formalism state norm test PASSED.')

    spinach_capture(norms=norms, mult_factor=mult_factor)


if __name__ == '__main__':
    normalization_2()
