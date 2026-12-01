"""
Internal consistency test for the state vectors and matrices
in each of the three formalisms supported by Spinach.

Translated from normalization_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import basis, create, spinach_capture, state


def normalization_1():
    """Internal norm consistency test across formalisms."""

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
    norm_diffs = np.zeros((6, 3), dtype=complex)

    # Compute norm differences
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

        # Convert to dense for norm computation
        Ux_d = Ux.toarray() if sparse.issparse(Ux) else np.asarray(Ux)
        Uy_d = Uy.toarray() if sparse.issparse(Uy) else np.asarray(Uy)
        Uz_d = Uz.toarray() if sparse.issparse(Uz) else np.asarray(Uz)
        Hx_d = Hx.toarray() if sparse.issparse(Hx) else np.asarray(Hx)
        Hy_d = Hy.toarray() if sparse.issparse(Hy) else np.asarray(Hy)
        Hz_d = Hz.toarray() if sparse.issparse(Hz) else np.asarray(Hz)

        norm_diffs[0, n] = np.linalg.norm(Ux_d) - np.linalg.norm(Uy_d)
        norm_diffs[1, n] = np.linalg.norm(Uy_d) - np.linalg.norm(Uz_d)
        norm_diffs[2, n] = np.linalg.norm(Uz_d) - np.linalg.norm(Ux_d)
        norm_diffs[3, n] = np.linalg.norm(Hx_d) - np.linalg.norm(Hy_d)
        norm_diffs[4, n] = np.linalg.norm(Hy_d) - np.linalg.norm(Hz_d)
        norm_diffs[5, n] = np.linalg.norm(Hz_d) - np.linalg.norm(Hx_d)

    # Display the answers
    if np.any(np.abs(norm_diffs) > 1e-6):
        raise RuntimeError('Internal norm consistency test FAILED.')
    else:
        print('Internal norm consistency test PASSED.')

    spinach_capture(Ux=Ux, Uy=Uy, Uz=Uz, Hx=Hx, Hy=Hy, Hz=Hz)


if __name__ == '__main__':
    normalization_1()
