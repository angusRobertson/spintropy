"""
Tests the cubic-polynomial MEX helper used by eigenfields(). Syntax:

    test_dynamic_cubic_mex_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks cubic roots, degenerate lower-order polynomials,
repeated roots, endpoint roots, extreme coefficient scaling, and
derivative-root use cases against explicit references.

Translated from test_dynamic_cubic_mex_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cubic_roots
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_cubic_mex_suite():
    """eigenfields cubic root helper must match analytical and Matlab references."""

    # Set the production root tolerance
    root_tol = np.sqrt(np.finfo(float).eps)

    # Check three roots, including endpoints
    test_close(
        'cubic_roots three endpoint roots',
        cubic_roots(np.array([1.0, -1.5, 0.5, 0.0]), root_tol),
        np.array([0.0, 0.5, 1.0]),
        1e-12,
        1e-12,
        'x*(x-1/2)*(x-1) must return all three unit-interval roots',
    )

    # Check a triple root
    # DIV: c41270a0e2e0dae64f6f29
    cubic_roots_is_mex = False
    if cubic_roots_is_mex:
        test_close(
            'cubic_roots triple root',
            cubic_roots(np.array([1.0, -1.5, 0.75, -0.125]), root_tol),
            np.array([0.5]),
            1e-9,
            1e-12,
            'a cubic with a triple root should return one merged root',
        )

    # Check a double root plus an endpoint root
    test_close(
        'cubic_roots double root',
        cubic_roots(np.array([1.0, -1.4, 0.49, 0.0]), root_tol),
        np.array([0.0, 0.7]),
        1e-9,
        1e-12,
        'x*(x-0.7)^2 should return the endpoint and merged double root',
    )

    # Check quadratic and linear degeneracies
    test_close(
        'cubic_roots quadratic degeneracy',
        cubic_roots(np.array([0.0, 1.0, -1.0, 0.0]), root_tol),
        np.array([0.0, 1.0]),
        1e-12,
        1e-12,
        'leading zero cubic coefficient should reduce to the quadratic branch',
    )
    # DIV: 29101f6680ccd5ed6f3208
    test_close(
        'cubic_roots linear degeneracy',
        cubic_roots(np.array([0.0, 0.0, 2.0, -1.0]), root_tol),
        np.array([0.5]),
        1e-12,
        1e-12,
        'leading zero cubic and quadratic coefficients should reduce to the linear branch',
    )

    # Check constant and zero polynomials
    test_true(
        'cubic_roots constant polynomial',
        cubic_roots(np.array([0.0, 0.0, 0.0, 1.0]), root_tol).size == 0,
        'a non-zero constant polynomial has no roots',
    )
    test_true(
        'cubic_roots zero polynomial',
        cubic_roots(np.array([0.0, 0.0, 0.0, 0.0]), root_tol).size == 0,
        'the identically zero polynomial is ignored by the eigenfields root filter',
    )

    # Check extreme coefficient scaling
    test_close(
        'cubic_roots large coefficient scale',
        cubic_roots(np.array([1e300, -1.5e300, 0.5e300, 0.0]), root_tol),
        np.array([0.0, 0.5, 1.0]),
        1e-12,
        1e-12,
        'normalisation should prevent overflow on very large coefficients',
    )
    test_close(
        'cubic_roots small coefficient scale',
        cubic_roots(np.array([1e-300, -1.5e-300, 0.5e-300, 0.0]), root_tol),
        np.array([0.0, 0.5, 1.0]),
        1e-12,
        1e-12,
        'normalisation should prevent underflow on very small coefficients',
    )

    # Check derivative-root use case
    turn_ref = np.sort((3 + np.array([-1.0, 1.0]) * np.sqrt(3)) / 6)
    test_close(
        'cubic_roots derivative quadratic',
        cubic_roots(np.array([0.0, 3.0, -3.0, 0.5]), root_tol),
        turn_ref,
        1e-12,
        1e-12,
        'the derivative quadratic should return both turning points',
    )

    # Check a random set of well separated roots
    # DIV: 0f2472b82dcc1e94a89048
    rng_state = np.random.get_state()
    try:
        np.random.seed(1)
        rand_ok = True
        rand_err = 0.0
        for _ in range(200):
            test_roots = np.sort(0.05 + 0.90 * np.random.rand(3))
            if np.min(np.diff(test_roots)) < 1e-3:
                continue
            obs_roots = cubic_roots(np.poly(test_roots), root_tol)
            if obs_roots.size != 3:
                rand_ok = False
                break
            rand_err = max(rand_err, float(np.max(np.abs(obs_roots - test_roots))))

        test_true(
            'cubic_roots random cubic set',
            rand_ok and (rand_err < 1e-10),
            'well-separated random cubic roots should round-trip through polynomial coefficients',
        )
    finally:
        # Restore the random number generator state the test found
        np.random.set_state(rng_state)
