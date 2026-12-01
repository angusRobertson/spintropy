"""
Tests remaining regularisation and inverse-problem utilities. Syntax:

    test_dynamic_remaining_regularisation_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks L-curve corner detection, positivity-constrained
Tikhonov inversion, and L1 sparsity targeting on compact analytical
inverse problems.

Translated from test_dynamic_remaining_regularisation_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import lcurve, tikhol1n, tikhonov
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = [pytest.mark.physics]


def test_dynamic_remaining_regularisation_suite():
    """Regularisation helpers must recover compact analytical inverse-problem references."""

    # Check L-curve analysis on a synthetic corner near lambda equals one
    lam = np.logspace(-3, 3, 9)
    err = np.sqrt(1 + lam**2)
    reg = np.sqrt(1 + lam**-2)
    lam_opt = lcurve(lam, err, reg, 'log')
    plt.close('all')
    test_true(
        'lcurve synthetic corner',
        lam_opt > 0.1 and lam_opt < 10,
        'the maximum-curvature point of the symmetric synthetic L-curve should lie near lambda=1',
    )

    # Check positivity-constrained Tikhonov inversion against a scalar analytic solution
    K = np.array([[1.0]])
    D = np.array([[1.0]])
    KtK = np.array([[1.0]])
    DtD = np.array([[1.0]])
    H = np.array([[4.0]])
    y = np.array([[2.0]])
    lambda_ = 1.0
    x_tikh, err_tikh, reg_tikh = tikhonov(K, D, KtK, DtD, H, y, lambda_)
    test_close(
        'tikhonov scalar solution',
        x_tikh,
        np.array([1.0]),
        1e-8,
        1e-8,
        'minimising (x-2)^2+x^2 with x>=0 gives x=1',
    )
    test_close('tikhonov scalar error', err_tikh, 1, 1e-8, 1e-8, 'the residual error at x=1 is (1-2)^2')
    test_close(
        'tikhonov scalar regularisation',
        reg_tikh,
        1,
        1e-8,
        1e-8,
        'the regularisation signal at x=1 is x^2',
    )

    # Check L1 sparsity targeting on an identity sensing matrix
    A = np.eye(3)
    y = np.array([[2.0], [0.0], [0.0]])
    x_l1, err_l1, reg_l1 = tikhol1n(A, y, 1)
    test_true(
        'tikhol1n sparse support',
        np.count_nonzero(np.abs(x_l1) > 1e-8) == 1 and x_l1[0] > 0,
        'identity data with one non-zero target should keep only the populated component',
    )
    test_true(
        'tikhol1n finite metrics',
        np.isfinite(err_l1) and np.isfinite(reg_l1) and err_l1 >= 0 and reg_l1 > 0,
        'tikhol1n() must return finite non-negative error and positive L1 regularisation metrics',
    )
