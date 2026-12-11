"""Tests for kernel/derivatives/fourlap.py: the explicit Fourier spectral Laplacian.

`fourlap(npoints, extents)` takes no spin system, and always builds the explicit matrix: it asks `fourdif` for the
second derivative of each axis with an empty option list. What is asserted here:

- **It is the Laplacian.** A product of Fourier modes is an eigenfunction, with the eigenvalue of the continuous
  operator, on unequal grids and periods, which also fixes the direct product order Z(x)Y(x)X.
- **It is the Kronecker sum** of the one-axis second derivatives.
- **Its storage**: the full second derivative matrix in one dimension, a sparse matrix in two and three.
- **The explicit route is requested**, whatever the caller's own spin system says elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.derivatives.fourlap as fourlap_module
from spintropy import fourdif, fourlap

EXPLICIT: dict = {'sys': {'enable': []}}


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _second_derivative(points: int, extent: float) -> np.ndarray:
    """The one-axis second derivative on a period of the given extent."""
    _, matrix = fourdif(EXPLICIT, points, 2)
    return (2 * np.pi / extent) ** 2 * matrix


def _mode(npoints, extents, wavenumbers) -> tuple[np.ndarray, float]:
    """A product of Fourier modes on the grid, vectorised column-wise, and its Laplacian eigenvalue."""
    axes = [np.arange(points) * extent / points for points, extent in zip(npoints, extents)]
    mesh = np.meshgrid(*axes, indexing='ij')
    field = np.ones(tuple(npoints), dtype=complex)
    eigenvalue = 0.0
    for coordinates, extent, wavenumber in zip(mesh, extents, wavenumbers):
        field = field * np.exp(2j * np.pi * wavenumber * coordinates / extent)
        eigenvalue -= (2 * np.pi * wavenumber / extent) ** 2
    return field.ravel(order='F'), eigenvalue


class TestItIsTheLaplacian:
    """Fourier modes are eigenfunctions, with the continuous operator's eigenvalues."""

    @pytest.mark.parametrize(
        'npoints, extents, wavenumbers',
        [
            ([16], [2 * np.pi], [1]),
            ([9], [3.0], [-3]),
            ([8, 9], [2.0, 5.0], [2, -1]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [1, -2, 3]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [0, 0, 2]),
        ],
    )
    def test_a_product_of_modes_is_an_eigenfunction(self, npoints, extents, wavenumbers):
        laplacian = fourlap(npoints, extents)
        mode, eigenvalue = _mode(npoints, extents, wavenumbers)
        assert laplacian.shape == (mode.size, mode.size)
        np.testing.assert_allclose(laplacian @ mode, eigenvalue * mode, rtol=0, atol=1e-10 * max(1.0, abs(eigenvalue)))

    def test_a_sine_on_the_unit_circle(self):
        grid, _ = fourdif(EXPLICIT, 16, 1)
        laplacian = fourlap(16, 2 * np.pi)
        np.testing.assert_allclose(laplacian @ np.sin(grid), -np.sin(grid), rtol=0, atol=1e-12)

    @pytest.mark.parametrize('npoints, extents', [([8], [3.0]), ([4, 5], [3.0, 4.0]), ([3, 4, 5], [3.0, 4.0, 5.0])])
    def test_a_constant_has_no_laplacian(self, npoints, extents):
        laplacian = _dense(fourlap(npoints, extents))
        scale = np.abs(laplacian).max()
        np.testing.assert_allclose(laplacian @ np.ones(laplacian.shape[0]), 0.0, rtol=0, atol=1e-12 * scale)


class TestItIsTheKroneckerSum:
    """L = Dzz (x) I (x) I + I (x) Dyy (x) I + I (x) I (x) Dxx, in the storage the header promises."""

    def test_one_dimension_is_the_full_second_derivative(self):
        laplacian = fourlap([9], [3.0])
        assert isinstance(laplacian, np.ndarray)
        np.testing.assert_array_equal(laplacian, _second_derivative(9, 3.0))

    def test_a_scalar_grid_is_one_dimension(self):
        np.testing.assert_array_equal(fourlap(9, 3.0), fourlap([9], [3.0]))

    def test_two_dimensions(self):
        laplacian = fourlap([4, 5], [3.0, 4.0])
        assert sps.issparse(laplacian)
        expected = np.kron(_second_derivative(5, 4.0), np.eye(4)) + np.kron(np.eye(5), _second_derivative(4, 3.0))
        np.testing.assert_allclose(laplacian.toarray(), expected, rtol=0, atol=1e-13 * np.abs(expected).max())

    def test_three_dimensions(self):
        laplacian = fourlap([3, 4, 5], [3.0, 4.0, 5.0])
        assert sps.issparse(laplacian)
        expected = (
            np.kron(np.kron(_second_derivative(5, 5.0), np.eye(4)), np.eye(3))
            + np.kron(np.kron(np.eye(5), _second_derivative(4, 4.0)), np.eye(3))
            + np.kron(np.kron(np.eye(5), np.eye(4)), _second_derivative(3, 3.0))
        )
        np.testing.assert_allclose(laplacian.toarray(), expected, rtol=0, atol=1e-13 * np.abs(expected).max())


class TestTheExplicitRouteIsRequested:
    """fourlap has no spin system of its own, and asks fourdif for a matrix every time."""

    @pytest.mark.parametrize('npoints, extents', [([8], [3.0]), ([4, 5], [3.0, 4.0]), ([3, 4, 5], [3.0, 4.0, 5.0])])
    def test_every_axis_is_differentiated_with_an_empty_option_list(self, monkeypatch, npoints, extents):
        requests = []
        real_fourdif = fourlap_module.fourdif

        def recording_fourdif(spin_system, points, order, **kwargs):
            requests.append((list(spin_system['sys']['enable']), points, order))
            return real_fourdif(spin_system, points, order, **kwargs)

        monkeypatch.setattr(fourlap_module, 'fourdif', recording_fourdif)
        fourlap(npoints, extents)
        assert requests == [([], points, 2) for points in npoints]


class TestTheInputChecks:
    """The refusals of the .m's grumble, and of its dimension switch."""

    @pytest.mark.parametrize('npoints', [[0, 4], [-3], [2.5, 4]])
    def test_grid_sizes_are_positive_whole_numbers(self, npoints):
        with pytest.raises(ValueError, match='npoints must be a three-element vector of positive integers'):
            fourlap(npoints, [1.0] * len(npoints))

    @pytest.mark.parametrize('extents', [[0.0, 1.0], [-1.0, 1.0]])
    def test_extents_are_positive(self, extents):
        with pytest.raises(ValueError, match='extents must be an array of positive real numbers'):
            fourlap([4, 5], extents)

    def test_four_dimensions_are_refused(self):
        with pytest.raises(ValueError, match='incorrect number of spatial dimensions'):
            fourlap([3, 3, 3, 3], [1.0, 1.0, 1.0, 1.0])
