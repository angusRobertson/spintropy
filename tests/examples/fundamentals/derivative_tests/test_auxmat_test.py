"""Contract test for examples/fundamentals/derivative_tests/auxmat_test.py.

The example checks the auxiliary-matrix derivative of `expm` against a
fourth-order central difference. That stencil's truncation error goes as h^4 and
its round-off as eps/h, so its error is smallest at h = eps^(1/5).

The example's generator L(a, b, c) is linear in a, so its first auxiliary block
holds L(x, y, z) and the slope dL/da, and each later matrix of the first stencil
is L(x + k*h, y, z). The step is therefore read from what reaches `expm`, and the
example's own three checks run against the real `expm`.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from spintropy.examples.fundamentals.derivative_tests import auxmat_test as example_module


def test_the_first_stencil_steps_by_the_fourth_order_increment(monkeypatch):
    """The four points of the first stencil lie at +h, -h, +2h and -2h, with h = eps^(1/5)."""

    # Record every matrix the example exponentiates
    exponentiated = []

    def recording_expm(matrix):
        exponentiated.append(matrix)
        return expm(matrix)

    monkeypatch.setattr(example_module, 'expm', recording_expm)

    # A fixed draw, since the example's matrices and coefficients are random
    np.random.seed(20261104)
    example_module.auxmat_test()

    # The auxiliary block holds the generator on its diagonal and the slope beside it
    dim = exponentiated[0].shape[0] // 2
    generator = exponentiated[0][:dim, :dim]
    slope = exponentiated[0][:dim, dim:]

    # Each stencil point is the generator moved along the slope by a multiple of h
    increment = np.finfo(float).eps ** (1 / 5)
    for point, multiple in zip(exponentiated[1:5], (1, -1, 2, -2), strict=True):
        step = np.vdot(slope, point - generator).real / np.vdot(slope, slope).real
        assert step == pytest.approx(multiple * increment, rel=1e-8)


def test_the_stencil_error_sits_at_the_floor_of_the_fourth_order_increment(monkeypatch):
    """The stencil's error is near eps^(4/5), far below the eps/h = 1.5e-8 of a step of sqrt(eps)."""

    # Record every matrix norm the example takes
    norms = []

    def recording_norm(matrix, order):
        norms.append(np.linalg.norm(matrix, order))
        return norms[-1]

    monkeypatch.setattr(example_module, 'norm', recording_norm)

    # A draw whose coefficients are small enough for round-off to set the error: 7e-13 at
    # eps^(1/5) and 6e-8 at sqrt(eps)
    np.random.seed(20261107)
    example_module.auxmat_test()

    # Three normalisations come first, then an error and a reference norm per parameter
    relative_errors = [error / reference for error, reference in zip(norms[3::2], norms[4::2], strict=True)]
    assert len(relative_errors) == 3
    assert max(relative_errors) < 1e-11
