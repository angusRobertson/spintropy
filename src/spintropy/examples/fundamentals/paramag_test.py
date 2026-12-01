"""
Paramagnetic chemical shift module tests.

Translated from paramag_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import ppcs, xyz2pms, xyz2hfc, hfc2pms


def paramag_test():
    """Paramagnetic chemical shift module tests."""

    # xyz2pms against ppcs
    chi = np.random.randn(3, 3)
    chi = (chi + chi.T) / 2
    nxyz = np.random.randn(1, 3)
    sxyz = np.random.randn(1, 3)
    pcs_a = ppcs(nxyz, sxyz, chi)
    pcs_b = np.trace(xyz2pms(nxyz, sxyz, chi)) / 3
    if abs(pcs_a - pcs_b) < 1e-6:
        print('Test 1 passed.')
    else:
        raise RuntimeError('Test 1 failed.')

    # xyz2hfc + hfc2pms against xyz2pms
    chi = np.random.randn(3, 3)
    chi = (chi + chi.T) / 2
    nxyz = np.random.randn(1, 3)
    mxyz = np.random.randn(1, 3)
    isotope = '15N'
    A = xyz2hfc(mxyz, nxyz, isotope)
    _, pms_tensor_a = hfc2pms(A, chi, isotope)
    pms_tensor_b = xyz2pms(nxyz, mxyz, chi)
    if np.linalg.norm(pms_tensor_a - pms_tensor_b, 'fro') < 1e-6:
        print('Test 2 passed.')
    else:
        raise RuntimeError('Test 2 failed.')


if __name__ == '__main__':
    paramag_test()
