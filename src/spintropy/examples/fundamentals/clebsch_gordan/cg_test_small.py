"""
Compares the output of Spinach Clebsch-Gordan function with the
arbitrary precision results returned by Mathematica.

Translated from cg_test_small.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import time

import numpy as np
from scipy.io import loadmat

from spintropy.demodata import demodata_path
from spintropy import clebsch_gordan, num2str, spinach_capture


def cg_test_small():
    """Clebsch-Gordan coefficient test against Mathematica (small quantum numbers)."""

    # Load the test file
    mat_data = loadmat(demodata_path('mat', 'cg_test_table_small.mat'))
    cg_test_table = mat_data['cg_test_table']

    # Loop over the lines of the table
    for n in range(cg_test_table.shape[0]):
        # Compute the CG coefficient
        tic = time.time()
        cg = clebsch_gordan(
            cg_test_table[n, 0],
            cg_test_table[n, 1],
            cg_test_table[n, 2],
            cg_test_table[n, 3],
            cg_test_table[n, 4],
            cg_test_table[n, 5],
        )
        elapsed = time.time() - tic
        print(num2str(elapsed) + ' seconds')

        # Compare with the Mathematica result
        difference = abs(cg_test_table[n, 6] - cg)
        if abs(difference) < 2 * np.finfo(float).eps:
            print(cg_test_table[n, :])
            print(num2str(difference) + ' - PASS')
            print('--------------------------------------------------------------')
        else:
            print(cg_test_table[n, :])
            raise RuntimeError(num2str(difference) + ' - FAIL')

    spinach_capture(difference=difference)


if __name__ == '__main__':
    cg_test_small()
