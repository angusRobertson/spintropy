"""Tests for kernel/conventions/transforms/mat2axrh.py.

Target: src/spintropy/kernel/conventions/transforms/mat2axrh.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import axrh2mat, mat2axrh


def test_a_logical_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='the input must be a real symmetric 3x3 matrix.'):
        mat2axrh(np.eye(3, dtype=bool))


def test_an_integer_gives_what_the_same_double_gives():
    with_integers = mat2axrh(np.diag([2, 4, 6]))
    with_doubles = mat2axrh(np.diag([2.0, 4.0, 6.0]))
    assert all(np.array_equal(left, right) for left, right in zip(with_integers, with_doubles))


@pytest.mark.parametrize('asymmetry', [1e-5, 1e-9, 1e-15])
def test_a_matrix_that_is_not_exactly_symmetric_is_refused(asymmetry):
    """The .m's issymmetric is exact, so an asymmetry that np.allclose forgives is refused."""

    matrix = np.array([[0.0, 1.0 + asymmetry, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='the input must be a real symmetric 3x3 matrix.'):
        mat2axrh(matrix)


def test_an_exactly_symmetric_matrix_gives_its_eigenvalue_parameters():
    """Identity: for diag(2, 4, 6) the axiality is 2*6-(2+4) and the rhombicity is 4-2."""

    iso, axiality, rhombicity, eigenvalues = mat2axrh(np.diag([2.0, 4.0, 6.0]))
    assert (iso, axiality, rhombicity) == (4.0, 6.0, 2.0)
    assert np.array_equal(eigenvalues, [2.0, 4.0, 6.0])


def test_one_unit_in_the_last_place_of_asymmetry_is_refused():
    """Measured in R2025b: the reference refuses [1 1+eps 0; 1 2 0; 0 0 3]."""

    matrix = np.array([[1.0, 1.0 + np.finfo(float).eps, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    with pytest.raises(ValueError, match='the input must be a real symmetric 3x3 matrix.'):
        mat2axrh(matrix)


def test_a_symmetric_matrix_gives_the_parameters_the_reference_prints():
    """Measured in R2025b, to the 15 digits printed."""

    matrix = np.array([[1.0, 0.5, 0.0], [0.5, 2.0, 0.25], [0.0, 0.25, 3.0]])
    iso, axiality, rhombicity, _ = mat2axrh(matrix)
    np.testing.assert_allclose([iso, axiality, rhombicity], [2.0, 3.19838556036603, 1.35650651887389], rtol=1e-14)


@pytest.mark.parametrize('angles', [(0.3, 1.1, -0.7), (2.5, 0.2, 1.9), (-1.3, 2.9, 0.4)])
def test_the_exact_check_still_admits_what_axrh2mat_builds(angles):
    """Identity: mat2axrh inverts axrh2mat, whose last line makes its matrix exactly symmetric."""

    iso, axiality, rhombicity, _ = mat2axrh(axrh2mat(1.5, 4.0, 1.25, *angles))
    np.testing.assert_allclose([iso, axiality, rhombicity], [1.5, 4.0, 1.25], rtol=1e-12)
