"""Tests for kernel/derivatives/fdmat.py: whole-number floats are sizes, as they are in MATLAB.

A MATLAB number literal is a double, so `fdmat(8.0, 5, 1)` is `fdmat(8, 5, 1)`, and the validation accepts a
whole-number float for `dim`, `nstenc` and `order` for that reason. The body uses them as a matrix extent and a range
bound, which numpy refuses for a float, so it converts them to int first.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float arguments and an exact derivative on both boundaries.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import fdmat


def _identical(first, second) -> bool:
    """Two sparse matrices with the same shape, dtype and entries, bit for bit."""
    return first.shape == second.shape and first.dtype == second.dtype and (first != second).nnz == 0


class TestWholeNumberFloatsAreSizes:
    """`f(8.0)` is `f(8)`, matrix for matrix."""

    @pytest.mark.parametrize('boundary', ['pbc', 'wall'])
    def test_a_float_dimension(self, boundary):
        assert _identical(fdmat(8.0, 5, 1, boundary), fdmat(8, 5, 1, boundary))

    @pytest.mark.parametrize('boundary', ['pbc', 'wall'])
    def test_a_float_stencil_size(self, boundary):
        assert _identical(fdmat(8, 5.0, 1, boundary), fdmat(8, 5, 1, boundary))

    @pytest.mark.parametrize('boundary', ['pbc', 'wall'])
    def test_a_float_order(self, boundary):
        assert _identical(fdmat(8, 5, 2.0, boundary), fdmat(8, 5, 2, boundary))

    @pytest.mark.parametrize('boundary', ['pbc', 'wall'])
    def test_every_argument_a_float(self, boundary):
        assert _identical(fdmat(9.0, 7.0, 3.0, boundary), fdmat(9, 7, 3, boundary))

    def test_the_default_boundary_is_still_periodic(self):
        assert _identical(fdmat(8.0, 5.0, 1.0), fdmat(8, 5, 1, 'pbc'))

    def test_numpy_integers_and_zero_dimensional_arrays_still_work(self):
        want = fdmat(8, 5, 1, 'wall')
        assert _identical(fdmat(np.int64(8), np.int32(5), np.array(1), 'wall'), want)
        assert _identical(fdmat(np.float64(8.0), np.array(5.0), np.float64(1.0), 'wall'), want)


class TestTheMatrixIsStillTheDerivative:
    """An identity that holds independently of the code under test: a 5-point stencil is exact on a cubic."""

    def test_the_wall_matrix_differentiates_a_cubic_exactly(self):
        grid = np.arange(8.0)
        first = fdmat(8.0, 5, 1, 'wall') @ grid**3
        second = fdmat(8.0, 5, 2.0, 'wall') @ grid**3
        np.testing.assert_allclose(first, 3.0 * grid**2, rtol=0, atol=1e-10)
        np.testing.assert_allclose(second, 6.0 * grid, rtol=0, atol=1e-10)

    def test_the_periodic_matrix_differentiates_a_wave_to_stencil_accuracy(self):
        points = 64
        grid = 2.0 * np.pi * np.arange(points) / points
        step = grid[1] - grid[0]
        derivative = fdmat(float(points), 5.0, 1.0, 'pbc') @ np.sin(grid) / step
        np.testing.assert_allclose(derivative, np.cos(grid), rtol=0, atol=1e-5)


# What a real MATLAB run of fdmat.m printed for each call, row by row
MATLAB_WALL_4_BY_5 = [
    [2.91666666666667, -8.66666666666667, 9.5, -4.66666666666667, 0.916666666666667],
    [0.916666666666667, -1.66666666666667, 0.5, 0.333333333333333, -0.0833333333333333],
    [-0.0833333333333333, 0.333333333333333, 0.5, -1.66666666666667, 0.916666666666667],
    [0.916666666666667, -4.66666666666667, 9.5, -8.66666666666667, 2.91666666666667],
]
MATLAB_WALL_3_BY_5 = [
    [2.91666666666667, -8.66666666666667, 9.5, -4.66666666666667, 0.916666666666667],
    [-0.0833333333333333, 0.333333333333333, 0.5, -1.66666666666667, 0.916666666666667],
    [0.916666666666667, -4.66666666666667, 9.5, -8.66666666666667, 2.91666666666667],
]
MATLAB_PBC_4_BY_5 = [
    [-2.5, 1.33333333333333, -0.0833333333333333, 1.33333333333333],
    [1.33333333333333, -2.5, 1.33333333333333, -0.0833333333333333],
    [-0.0833333333333333, 1.33333333333333, -2.5, 1.33333333333333],
    [1.33333333333333, -0.0833333333333333, 1.33333333333333, -2.5],
]


class TestAStencilWiderThanTheGrid:
    """A stencil longer than the grid grows the matrix past its end, as MATLAB's indexed assignment does."""

    @pytest.mark.parametrize(
        'dim, expected',
        [(4, MATLAB_WALL_4_BY_5), (3, MATLAB_WALL_3_BY_5)],
        ids=['4-by-5', '3-by-5'],
    )
    def test_the_wall_matrix_is_what_matlab_printed(self, dim, expected):
        """fdmat(dim, 5, 2, 'wall') has dim rows and 5 columns, with the entries MATLAB printed."""

        D = fdmat(dim, 5, 2, 'wall')

        assert D.shape == (dim, 5)
        np.testing.assert_allclose(D.toarray(), np.array(expected), rtol=1e-14, atol=0)

    def test_the_periodic_matrix_keeps_its_last_wins_columns(self):
        """fdmat(4, 5, 2, 'pbc') is square, and a repeated column keeps the last write, as before."""

        D = fdmat(4, 5, 2, 'pbc')

        assert D.shape == (4, 4)
        np.testing.assert_allclose(D.toarray(), np.array(MATLAB_PBC_4_BY_5), rtol=1e-14, atol=0)

    def test_a_stencil_that_fits_still_gives_a_square_matrix(self):
        """With nstenc <= dim, nothing grows: the wall matrix is dim by dim."""

        assert fdmat(8, 5, 2, 'wall').shape == (8, 8)


# fmt: off
MATLAB_WALL_3_BY_9_FLAT = [
    -0.00178571428571429, 0.0142857142857143, -0.0388888888888889, -0.0499999999999999, 1.375, -2.62222222222222,
    1.45, -0.135714285714286, 0.00932539682539683, -0.0517857142857143, 0.475396825396825, -1.95, 4.7,
    -7.34722222222222, 7.65, -4.15, 0.0253968253968256, 0.648214285714286, -0.0517857142857143, 1.11428571428571,
    -1.83888888888889, 0.200000000000001, 1.125, -0.822222222222222, 0.35, -0.0857142857142857, 0.00932539682539683,
    0.00932539682539683, -0.135714285714286, 1.45, -2.62222222222222, 1.375, -0.0499999999999999, -0.0388888888888889,
    0.0142857142857143, -0.00178571428571429,
]
# fmt: on


def test_a_stencil_longer_than_the_grid_grows_the_rows_as_well_as_the_columns():
    """fdmat(3, 9, 2, 'wall') is 4 by 9, as MATLAB returned: the sided fill reaches row 4 and the matrix grows."""

    D = fdmat(3, 9, 2, 'wall')

    assert D.shape == (4, 9)
    np.testing.assert_allclose(D.toarray(), np.array(MATLAB_WALL_3_BY_9_FLAT).reshape(4, 9), rtol=1e-12, atol=1e-14)
