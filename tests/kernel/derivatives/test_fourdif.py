"""Tests for kernel/derivatives/fourdif.py: a whole-number float N is a grid size.

A MATLAB number literal is a double, so `fourdif(8.0, 1)` is `fourdif(8, 1)`. The validation accepts the whole-number
float for that reason, and the body converts N to int before any branch sizes an array with it.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float arguments and the derivative of a wave.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import spintropy.kernel.derivatives.fourdif as fourdif_module
from spintropy import fourdif


class TestWholeNumberFloatsAreSizes:
    """`f(8.0, m)` is `f(8, m)`, array for array."""

    @pytest.mark.parametrize('points', [7, 8])
    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_a_float_grid_size(self, points, order):
        grid_float, matrix_float = fourdif(float(points), order)
        grid_int, matrix_int = fourdif(points, order)
        np.testing.assert_array_equal(grid_float, grid_int)
        np.testing.assert_array_equal(matrix_float, matrix_int)

    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_a_float_order(self, order):
        grid_float, matrix_float = fourdif(8, float(order))
        grid_int, matrix_int = fourdif(8, order)
        np.testing.assert_array_equal(grid_float, grid_int)
        np.testing.assert_array_equal(matrix_float, matrix_int)

    def test_both_floats(self):
        for want, got in zip(fourdif(9, 3), fourdif(9.0, 3.0)):
            np.testing.assert_array_equal(got, want)

    def test_numpy_integers_still_work(self):
        for want, got in zip(fourdif(8, 2), fourdif(np.int64(8), np.int32(2))):
            np.testing.assert_array_equal(got, want)


class TestTheMatrixIsStillTheDerivative:
    """An identity independent of the code under test: the spectral matrix differentiates a wave exactly."""

    def test_the_first_derivative_of_a_sine(self):
        grid, matrix = fourdif(8.0, 1)
        assert grid.shape == (8,)
        assert matrix.shape == (8, 8)
        np.testing.assert_allclose(matrix @ np.sin(grid), np.cos(grid), rtol=0, atol=1e-12)

    def test_the_second_derivative_of_a_sine(self):
        grid, matrix = fourdif(9.0, 2.0)
        np.testing.assert_allclose(matrix @ np.sin(grid), -np.sin(grid), rtol=0, atol=1e-12)


class TestTheMatrixGate:
    """As the .m's `if (nargout>1)`: a caller that wants the grid alone builds no matrix."""

    @pytest.fixture
    def toeplitz_calls(self, monkeypatch) -> list:
        calls: list = []
        real_toeplitz = fourdif_module.toeplitz

        def counting_toeplitz(*args):
            calls.append(args)
            return real_toeplitz(*args)

        monkeypatch.setattr(fourdif_module, 'toeplitz', counting_toeplitz)
        return calls

    def test_the_default_builds_the_matrix(self, toeplitz_calls):
        _, matrix = fourdif(8, 1)
        assert len(toeplitz_calls) == 1
        assert matrix is not None

    def test_the_grid_alone_builds_no_matrix(self, toeplitz_calls):
        _, matrix = fourdif(8, 1, compute_dm=False)
        assert toeplitz_calls == []
        assert matrix is None

    @pytest.mark.parametrize('points', [7, 8])
    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_the_gate_changes_no_value(self, points, order):
        grid_gated, _ = fourdif(points, order, compute_dm=False)
        grid_full, matrix_full = fourdif(points, order, compute_dm=True)
        grid_default, matrix_default = fourdif(points, order)
        assert grid_gated.tobytes() == grid_full.tobytes() == grid_default.tobytes()
        assert matrix_full.tobytes() == matrix_default.tobytes()

    def test_the_flag_must_be_true_or_false(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = fourdif
        with pytest.raises(ValueError, match='compute_dm must be True or False'):
            call(8, 1, compute_dm=0)

    def test_the_flag_is_a_keyword(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = fourdif
        with pytest.raises(TypeError):
            call(8, 1, False)


class TestWhatMatlabReturns:
    """fourdif.m's own numbers, printed by R2025b at one output and at two."""

    # N, m, the second grid point, and the matrix's first column and first row; the grid was the same at both nargout
    # fmt: off
    CASES = [
        (5, 1, 1.2566370614359172,
         [0, -0.85065080835203988, 0.52573111211913359, -0.52573111211913359, 0.85065080835203988],
         [0, 0.85065080835203988, -0.52573111211913359, 0.52573111211913359, -0.85065080835203988]),
        (6, 1, 1.0471975511965976,
         [0, -0.86602540378443871, 0.28867513459481298, -3.061616997868383e-17,
          -0.28867513459481298, 0.86602540378443871],
         [0, 0.86602540378443871, -0.28867513459481298, 3.061616997868383e-17,
          0.28867513459481298, -0.86602540378443871]),
        (6, 2, 1.0471975511965976,
         [-3.166666666666667, 2.0000000000000009, -0.66666666666666685, 0.5, -0.66666666666666685, 2.0000000000000009],
         [-3.166666666666667, 2.0000000000000009, -0.66666666666666685, 0.5, -0.66666666666666685, 2.0000000000000009]),
        (5, 3, 1.2566370614359172,
         [0, 2.2613354138539754, -2.8082667512275021, 2.8082667512275021, -2.2613354138539754],
         [0, -2.2613354138539754, 2.8082667512275021, -2.8082667512275021, 2.2613354138539754]),
    ]
    # fmt: on

    @pytest.mark.parametrize('points, order, second_point, first_column, first_row', CASES)
    def test_the_default_builds_the_matrix_of_the_mfile(self, points, order, second_point, first_column, first_row):
        grid, matrix = fourdif(points, order)
        assert grid[1] == pytest.approx(second_point, rel=1e-15)
        np.testing.assert_allclose(matrix[:, 0], first_column, rtol=0, atol=1e-13)
        np.testing.assert_allclose(matrix[0, :], first_row, rtol=0, atol=1e-13)

    @pytest.mark.parametrize('points, order, second_point, first_column, first_row', CASES)
    def test_the_grid_alone_is_the_mfiles_grid(self, points, order, second_point, first_column, first_row):
        grid, matrix = fourdif(points, order, compute_dm=False)
        assert matrix is None
        assert grid.shape == (points,)
        assert grid[1] == pytest.approx(second_point, rel=1e-15)
