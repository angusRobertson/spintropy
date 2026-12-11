"""Tests for kernel/derivatives/fourdif.py: the explicit matrix, and the implicit one that 'polyadic' switches on.

`fourdif(spin_system, N, m)` reads one thing from the spin system: whether `'polyadic'` is in its `sys.enable` list.
Without it the answer is the explicit differentiation matrix, as before. With it the answer is a polyadic that applies
the derivative by an inverse FFT, a diagonal multiplier and an FFT, and never forms the matrix.

What is asserted here:

- **The switch.** `'polyadic'` and nothing else selects the implicit route, and the explicit route builds what it
  built before the switch existed.
- **The implicit matrix is the explicit one**, as an action, an adjoint action and a transpose action on complex
  blocks, and on Fourier modes, whose derivatives are known in closed form.
- **The Nyquist mode** of an even grid is annihilated by an odd derivative and kept by an even one.
- **A whole-number float N is a grid size**, as a MATLAB double is.
- **The numbers are MATLAB's**, at one output and at two, and for the implicit action.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.derivatives.fourdif as fourdif_module
from spintropy import Polyadic, fourdif

EXPLICIT: dict = {'sys': {'enable': []}}
IMPLICIT: dict = {'sys': {'enable': ['polyadic']}}


def _complex_block(points: int) -> np.ndarray:
    """Three complex columns with no symmetry, the block upstream's own regression check uses."""
    ramp = np.arange(1, 3 * points + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(points, 3, order='F')


class TestWholeNumberFloatsAreSizes:
    """`f(8.0, m)` is `f(8, m)`, array for array."""

    @pytest.mark.parametrize('points', [7, 8])
    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_a_float_grid_size(self, points, order):
        grid_float, matrix_float = fourdif(EXPLICIT, float(points), order)
        grid_int, matrix_int = fourdif(EXPLICIT, points, order)
        np.testing.assert_array_equal(grid_float, grid_int)
        np.testing.assert_array_equal(matrix_float, matrix_int)

    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_a_float_order(self, order):
        grid_float, matrix_float = fourdif(EXPLICIT, 8, float(order))
        grid_int, matrix_int = fourdif(EXPLICIT, 8, order)
        np.testing.assert_array_equal(grid_float, grid_int)
        np.testing.assert_array_equal(matrix_float, matrix_int)

    def test_both_floats(self):
        for want, got in zip(fourdif(EXPLICIT, 9, 3), fourdif(EXPLICIT, 9.0, 3.0)):
            np.testing.assert_array_equal(got, want)

    def test_numpy_integers_still_work(self):
        for want, got in zip(fourdif(EXPLICIT, 8, 2), fourdif(EXPLICIT, np.int64(8), np.int32(2))):
            np.testing.assert_array_equal(got, want)

    @pytest.mark.parametrize('order', [1, 2, 3])
    def test_a_float_grid_size_on_the_implicit_route(self, order):
        block = _complex_block(8)
        _, from_float = fourdif(IMPLICIT, 8.0, float(order))
        _, from_int = fourdif(IMPLICIT, 8, order)
        np.testing.assert_array_equal(from_float @ block, from_int @ block)


class TestTheMatrixIsStillTheDerivative:
    """An identity independent of the code under test: the spectral matrix differentiates a wave exactly."""

    def test_the_first_derivative_of_a_sine(self):
        grid, matrix = fourdif(EXPLICIT, 8.0, 1)
        assert grid.shape == (8,)
        assert matrix.shape == (8, 8)
        np.testing.assert_allclose(matrix @ np.sin(grid), np.cos(grid), rtol=0, atol=1e-12)

    def test_the_second_derivative_of_a_sine(self):
        grid, matrix = fourdif(EXPLICIT, 9.0, 2.0)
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

    @pytest.fixture
    def kernel_calls(self, monkeypatch) -> list:
        calls: list = []
        real_fftdiff = fourdif_module.fftdiff

        def counting_fftdiff(*args):
            calls.append(args)
            return real_fftdiff(*args)

        monkeypatch.setattr(fourdif_module, 'fftdiff', counting_fftdiff)
        return calls

    def test_the_default_builds_the_matrix(self, toeplitz_calls):
        _, matrix = fourdif(EXPLICIT, 8, 1)
        assert len(toeplitz_calls) == 1
        assert matrix is not None

    def test_the_grid_alone_builds_no_matrix(self, toeplitz_calls):
        _, matrix = fourdif(EXPLICIT, 8, 1, compute_dm=False)
        assert toeplitz_calls == []
        assert matrix is None

    def test_the_grid_alone_builds_no_implicit_matrix_either(self, toeplitz_calls, kernel_calls):
        grid, matrix = fourdif(IMPLICIT, 8, 1, compute_dm=False)
        assert toeplitz_calls == []
        assert kernel_calls == []
        assert matrix is None
        np.testing.assert_array_equal(grid, fourdif(EXPLICIT, 8, 1)[0])

    @pytest.mark.parametrize('points', [7, 8])
    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_the_gate_changes_no_value(self, points, order):
        grid_gated, _ = fourdif(EXPLICIT, points, order, compute_dm=False)
        grid_full, matrix_full = fourdif(EXPLICIT, points, order, compute_dm=True)
        grid_default, matrix_default = fourdif(EXPLICIT, points, order)
        assert grid_gated.tobytes() == grid_full.tobytes() == grid_default.tobytes()
        assert matrix_full.tobytes() == matrix_default.tobytes()

    def test_the_flag_must_be_true_or_false(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = fourdif
        with pytest.raises(ValueError, match='compute_dm must be True or False'):
            call(EXPLICIT, 8, 1, compute_dm=0)

    def test_the_flag_is_a_keyword(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = fourdif
        with pytest.raises(TypeError):
            call(EXPLICIT, 8, 1, False)


class TestThePolyadicSwitch:
    """`'polyadic'` in `sys.enable`, and nothing else, selects the implicit route."""

    def test_enabled_returns_an_action_only_polyadic(self, monkeypatch):
        def refuse(*args):
            raise AssertionError('the implicit route must not build the explicit matrix')

        monkeypatch.setattr(fourdif_module, 'toeplitz', refuse)
        _, matrix = fourdif(IMPLICIT, 8, 1)
        assert isinstance(matrix, Polyadic)
        assert matrix.shape == (8, 8)
        assert callable(matrix.cores[0][0])

    def test_disabled_returns_the_explicit_matrix(self, monkeypatch):
        def refuse(*args):
            raise AssertionError('the explicit route must not build the spectral multiplier')

        monkeypatch.setattr(fourdif_module, 'fftdiff', refuse)
        _, matrix = fourdif(EXPLICIT, 8, 1)
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (8, 8)

    @pytest.mark.parametrize('enable', [['gpu'], ['greedy', 'prop_cache'], ['Polyadic'], ['polyadic ']])
    def test_any_other_option_leaves_the_explicit_matrix(self, enable):
        _, reference = fourdif(EXPLICIT, 9, 2)
        _, matrix = fourdif({'sys': {'enable': enable}}, 9, 2)
        assert isinstance(matrix, np.ndarray)
        assert matrix.tobytes() == reference.tobytes()

    def test_the_option_is_found_among_others(self):
        _, matrix = fourdif({'sys': {'enable': ['greedy', 'polyadic', 'gpu']}}, 8, 1)
        assert isinstance(matrix, Polyadic)

    def test_the_grid_is_the_same_on_both_routes(self):
        for points in (1, 2, 7, 8):
            assert fourdif(IMPLICIT, points, 1)[0].tobytes() == fourdif(EXPLICIT, points, 1)[0].tobytes()

    def test_the_callers_option_list_is_left_alone(self):
        system = {'sys': {'enable': ['polyadic', 'gpu']}}
        fourdif(system, 8, 1)
        assert system == {'sys': {'enable': ['polyadic', 'gpu']}}

    @pytest.mark.parametrize(
        'system',
        [
            None,
            [],
            'polyadic',
            {},
            {'sys': None},
            {'sys': {}},
            {'sys': {'enable': 'polyadic'}},
            {'sys': {'enable': None}},
        ],
    )
    def test_a_system_without_an_option_list_is_refused(self, system):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = fourdif
        with pytest.raises(ValueError, match='spin_system.sys.enable must be a list of option names'):
            call(system, 8, 1)

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, 0, -3, 2.5])
    def test_a_grid_size_must_be_a_finite_positive_whole_number(self, bad):
        with pytest.raises(ValueError, match='N must be a positive real integer'):
            fourdif(EXPLICIT, bad, 1)

    @pytest.mark.parametrize('bad', [np.nan, np.inf, 0, -1, 1.5])
    def test_an_order_must_be_a_finite_positive_whole_number(self, bad):
        with pytest.raises(ValueError, match='m must be a positive real integer'):
            fourdif(EXPLICIT, 8, bad)


class TestTheImplicitMatrixIsTheExplicitOne:
    """Two routes that share no arithmetic: closed-form Toeplitz entries against FFT, multiplier and inverse FFT."""

    @pytest.mark.parametrize('points', [2, 3, 8, 9, 32])
    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_action_adjoint_and_transpose(self, points, order):
        _, explicit = fourdif(EXPLICIT, points, order)
        _, implicit = fourdif(IMPLICIT, points, order)
        block = _complex_block(points)
        scale = np.abs(explicit).max() * np.abs(block).max()
        tolerance = 1e-12 * max(scale, 1.0)
        np.testing.assert_allclose(implicit @ block, explicit @ block, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit.conj().T @ block, explicit.conj().T @ block, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit.T @ block, explicit.T @ block, rtol=0, atol=tolerance)

    @pytest.mark.parametrize('points', [7, 8])
    @pytest.mark.parametrize('order', [1, 2, 3, 4, 5])
    def test_a_fourier_mode_is_an_eigenvector(self, points, order):
        grid, implicit = fourdif(IMPLICIT, points, order)
        for wavenumber in range(-((points - 1) // 2), (points - 1) // 2 + 1):
            mode = np.exp(1j * wavenumber * grid)
            expected = (1j * wavenumber) ** order * mode
            np.testing.assert_allclose(implicit @ mode, expected, rtol=0, atol=1e-11 * max(1, abs(wavenumber)) ** order)

    def test_a_scaled_matrix_differentiates_on_another_period(self):
        extent = 3.0
        grid, implicit = fourdif(IMPLICIT, 16, 1)
        positions = grid * extent / (2 * np.pi)
        scaled = (2 * np.pi / extent) * implicit
        assert isinstance(scaled, Polyadic)
        wave = np.sin(2 * np.pi * positions / extent)
        expected = (2 * np.pi / extent) * np.cos(2 * np.pi * positions / extent)
        np.testing.assert_allclose(scaled @ wave, expected, rtol=0, atol=1e-12)

    def test_the_action_takes_a_vector_and_a_block(self):
        _, explicit = fourdif(EXPLICIT, 9, 1)
        _, implicit = fourdif(IMPLICIT, 9, 1)
        block = _complex_block(9)
        assert (implicit @ block).shape == (9, 3)
        assert (implicit @ block[:, 0]).shape == (9,)
        np.testing.assert_allclose(implicit @ block[:, 0], explicit @ block[:, 0], rtol=0, atol=1e-12)

    def test_it_survives_a_pickle(self):
        _, implicit = fourdif(IMPLICIT, 9, 3)
        clone = pickle.loads(pickle.dumps(implicit))
        block = _complex_block(9)
        np.testing.assert_array_equal(clone @ block, implicit @ block)
        np.testing.assert_array_equal(clone.conj().T @ block, implicit.conj().T @ block)

    def test_it_cannot_be_opened_into_a_matrix(self):
        _, implicit = fourdif(IMPLICIT, 8, 1)
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            implicit.inflate()
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            implicit.full()

    def test_one_point_has_a_zero_derivative(self):
        _, implicit = fourdif(IMPLICIT, 1, 1)
        assert sps.issparse(implicit)
        assert implicit.shape == (1, 1)
        assert implicit.nnz == 0


class TestTheNyquistMode:
    """On an even grid the mode (-1)^j has no well-defined odd derivative, and a real even one."""

    @pytest.mark.parametrize('points', [2, 8, 32])
    @pytest.mark.parametrize('order', [1, 3, 5])
    def test_an_odd_derivative_annihilates_it(self, points, order):
        _, implicit = fourdif(IMPLICIT, points, order)
        nyquist = (-1.0) ** np.arange(points)
        np.testing.assert_allclose(implicit @ nyquist, np.zeros(points), rtol=0, atol=1e-12 * (points / 2) ** order)

    @pytest.mark.parametrize('points', [2, 8, 32])
    @pytest.mark.parametrize('order', [2, 4])
    def test_an_even_derivative_keeps_it(self, points, order):
        _, implicit = fourdif(IMPLICIT, points, order)
        nyquist = (-1.0) ** np.arange(points)
        eigenvalue = (-1.0) ** (order // 2) * (points / 2) ** order
        np.testing.assert_allclose(implicit @ nyquist, eigenvalue * nyquist, rtol=0, atol=1e-12 * abs(eigenvalue))

    def test_the_zeroed_entry_is_the_nyquist_one(self):
        # A multiplier zeroed one place off would kill a resolved mode and leave the Nyquist one standing
        grid, implicit = fourdif(IMPLICIT, 8, 1)
        highest_resolved = np.exp(3j * grid)
        np.testing.assert_allclose(implicit @ highest_resolved, 3j * highest_resolved, rtol=0, atol=1e-12)
        lowest_resolved = np.exp(-3j * grid)
        np.testing.assert_allclose(implicit @ lowest_resolved, -3j * lowest_resolved, rtol=0, atol=1e-12)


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
        grid, matrix = fourdif(EXPLICIT, points, order)
        assert grid[1] == pytest.approx(second_point, rel=1e-15)
        np.testing.assert_allclose(matrix[:, 0], first_column, rtol=0, atol=1e-13)
        np.testing.assert_allclose(matrix[0, :], first_row, rtol=0, atol=1e-13)

    @pytest.mark.parametrize('points, order, second_point, first_column, first_row', CASES)
    def test_the_grid_alone_is_the_mfiles_grid(self, points, order, second_point, first_column, first_row):
        grid, matrix = fourdif(EXPLICIT, points, order, compute_dm=False)
        assert matrix is None
        assert grid.shape == (points,)
        assert grid[1] == pytest.approx(second_point, rel=1e-15)

    @pytest.mark.parametrize('points, order, second_point, first_column, first_row', CASES)
    def test_the_implicit_matrix_has_the_mfiles_first_column_and_row(
        self, points, order, second_point, first_column, first_row
    ):
        # The explicit matrix printed by MATLAB is the reference for the implicit action on the unit vectors
        _, implicit = fourdif(IMPLICIT, points, order)
        opened = implicit @ np.eye(points)
        np.testing.assert_allclose(opened[:, 0], first_column, rtol=0, atol=1e-12)
        np.testing.assert_allclose(opened[0, :], first_row, rtol=0, atol=1e-12)
