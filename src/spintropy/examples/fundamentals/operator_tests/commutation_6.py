"""
Commutation and product relations for Pauli and
central transition operators.

Translated from commutation_6.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import centrans, comm, ct2ist, irr_sph_ten, pauli, spinach_capture


def commutation_6():
    """SU(2) commutator, ladder and IST expansion checks for Pauli and central transition operators."""

    # Accuracy threshold
    tol = 1e-10

    # Test SU(2) relations for Pauli operators
    for mult in [2, 3, 4, 7]:
        # Build Pauli operators
        sigma = pauli(mult)

        # Check angular momentum commutators
        # DIV: 5af55065d3b14b61d067f6
        err_xy = spnorm(comm(sigma['x'], sigma['y']) - 1j * sigma['z'], 'fro')
        err_yz = spnorm(comm(sigma['y'], sigma['z']) - 1j * sigma['x'], 'fro')
        err_zx = spnorm(comm(sigma['z'], sigma['x']) - 1j * sigma['y'], 'fro')

        # Check ladder operator definitions
        err_p = spnorm(sigma['p'] - (sigma['x'] + 1j * sigma['y']), 'fro')
        err_m = spnorm(sigma['m'] - (sigma['x'] - 1j * sigma['y']), 'fro')

        # Report Pauli operator failures
        # DIV: e118b2479d47cd05e2c686
        if np.nanmax([err_xy, err_yz, err_zx, err_p, err_m]) > tol:
            raise RuntimeError('Pauli operator commutation test FAILED.')

    print('Pauli operator commutation test PASSED.')

    # Test SU(2) relations for central transition operators
    for mult in [4, 6, 8]:
        # Build central transition operators
        ct_x = centrans(mult, 'x')
        ct_y = centrans(mult, 'y')
        ct_z = centrans(mult, 'z')
        ct_p = centrans(mult, '+')
        ct_m = centrans(mult, '-')

        # Build central transition support projector
        # DIV: 88b8e2c45684d3ed2d0340
        proj = np.zeros((mult, mult))
        proj[mult // 2 - 1, mult // 2 - 1] = 1
        proj[mult // 2, mult // 2] = 1

        # Check commutators and product identities
        err_comm = spnorm(comm(ct_x, ct_y) - 1j * ct_z, 'fro')
        err_lad_1 = spnorm(comm(ct_z, ct_p) - ct_p, 'fro')
        err_lad_2 = spnorm(comm(ct_z, ct_m) + ct_m, 'fro')
        err_lad_3 = spnorm(comm(ct_p, ct_m) - 2 * ct_z, 'fro')

        # The product identity mixes a sparse operator with a dense projector
        # DIV: c7d6701bf00bf81f9911d5
        err_prod = np.linalg.norm((ct_p @ ct_m).toarray() - (ct_z.toarray() + proj / 2), 'fro')

        # Report central transition failures
        if np.nanmax([err_comm, err_lad_1, err_lad_2, err_lad_3, err_prod]) > tol:
            raise RuntimeError('CT commutation test FAILED.')

    print('CT commutation test PASSED.')

    # Test central transition IST expansions
    for mult in [4, 6, 8]:
        for op_type in ['x', 'y', 'z', '+', '-']:
            # Build central transition operator
            ct_op = centrans(mult, op_type)

            # Obtain IST expansion.
            states, coeffs = ct2ist(mult, op_type)
            ist = irr_sph_ten(mult)

            # Reconstruct the operator from IST basis terms
            ct_rec = np.zeros((mult, mult), dtype=complex)
            for n in range(states.size):
                # DIV: 71cd622e67ce8c174fd4e7
                ct_rec = ct_rec + coeffs[n] * ist[states[n]].toarray()

            # Report IST expansion failures
            if np.linalg.norm(ct_op.toarray() - ct_rec, 'fro') > tol:
                raise RuntimeError('CT IST expansion test FAILED.')

    print('CT IST expansion test PASSED.')

    # The operators of the last pass, under the names the comparison joins on
    # DIV: 5eb564d548c2d3c7a49852
    CTx = ct_x
    CTy = ct_y
    CTz = ct_z
    CTp = ct_p
    CTm = ct_m
    C_rec = ct_rec

    spinach_capture(states=states, coeffs=coeffs, C_rec=C_rec, CTx=CTx, CTy=CTy, CTz=CTz, CTp=CTp, CTm=CTm)


if __name__ == '__main__':
    commutation_6()
