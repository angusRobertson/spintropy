"""Tests for kernel/derivatives/fourlap_poly.py: the Fourier Laplacian that follows the 'polyadic' switch.

`fourlap_poly(spin_system, npoints, extents)` returns `fourlap(npoints, extents)` itself unless `'polyadic'` is in
`spin_system['sys']['enable']`. With it, the Laplacian is a polyadic of one term per axis, each a second derivative
applied by FFT beside identities, in reverse tensor order. What is asserted here:

- **The switch**, in both directions, and that the disabled route is `fourlap`'s own answer.
- **The implicit Laplacian is the explicit one** as an action and an adjoint action, annihilates constants, and has
  the continuous operator's eigenvalues on products of Fourier modes with unequal grids and periods, which fixes
  the tensor order.
- **The Nyquist mode** keeps its second derivative.
- **Diffusion**: an exponential action of the implicit Laplacian reproduces the explicit matrix exponential.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg as spl
import scipy.sparse as sps

import spintropy.kernel.derivatives.fourlap_poly as fourlap_poly_module
from spintropy import Polyadic, fourlap, step
from spintropy.kernel.derivatives.fourlap_poly import fourlap_poly

EXPLICIT: dict = {'sys': {'enable': []}}
IMPLICIT: dict = {'sys': {'enable': ['polyadic']}}

# The grids of upstream's own regression check: one point, even, odd, and unequal axes in two and three dimensions
GRIDS = [
    pytest.param([8], id='8'),
    pytest.param([9], id='9'),
    pytest.param([4, 5], id='4x5'),
    pytest.param([3, 4, 5], id='3x4x5'),
]


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _periods(points) -> list[float]:
    return [float(2 + (axis + 1)) for axis in range(len(points))]


def _complex_columns(dimension: int) -> np.ndarray:
    ramp = np.arange(1, 2 * dimension + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(dimension, 2, order='F')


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


class TestTheSwitch:
    """'polyadic' selects the implicit Laplacian; anything else is fourlap's explicit matrix."""

    @pytest.mark.parametrize('points', [pytest.param([1], id='1'), *GRIDS])
    @pytest.mark.parametrize('enable', [[], ['greedy', 'gpu']])
    def test_disabled_is_fourlap_itself(self, points, enable):
        reference = fourlap(points, _periods(points))
        explicit = fourlap_poly({'sys': {'enable': enable}}, points, _periods(points))
        assert type(explicit) is type(reference)
        np.testing.assert_array_equal(_dense(explicit), _dense(reference))

    @pytest.mark.parametrize('points', GRIDS)
    def test_enabled_is_a_polyadic_of_one_term_per_axis(self, points):
        implicit = fourlap_poly(IMPLICIT, points, _periods(points))
        nvoxels = int(np.prod(points))
        assert isinstance(implicit, Polyadic)
        assert implicit.shape == (nvoxels, nvoxels)
        assert len(implicit.cores) == len(points)
        assert not implicit.prefix and not implicit.suffix
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            implicit.inflate()

    def test_disabled_calls_fourlap_and_enabled_does_not(self, monkeypatch):
        calls = []
        real_fourlap = fourlap_poly_module.fourlap

        def recording_fourlap(npoints, extents):
            calls.append((npoints, extents))
            return real_fourlap(npoints, extents)

        monkeypatch.setattr(fourlap_poly_module, 'fourlap', recording_fourlap)
        fourlap_poly(IMPLICIT, [4, 5], [3.0, 4.0])
        assert calls == []
        fourlap_poly(EXPLICIT, [4, 5], [3.0, 4.0])
        assert calls == [([4, 5], [3.0, 4.0])]

    def test_enabled_differentiates_with_the_callers_spin_system(self, monkeypatch):
        received = []
        real_fourdif = fourlap_poly_module.fourdif

        def recording_fourdif(spin_system, points, order, **kwargs):
            received.append((spin_system, points, order))
            return real_fourdif(spin_system, points, order, **kwargs)

        monkeypatch.setattr(fourlap_poly_module, 'fourdif', recording_fourdif)
        fourlap_poly(IMPLICIT, [3, 4, 5], [3.0, 4.0, 5.0])
        assert [(points, order) for _, points, order in received] == [(3, 2), (4, 2), (5, 2)]
        assert all(spin_system is IMPLICIT for spin_system, _, _ in received)

    def test_a_scalar_grid_is_one_dimension(self):
        columns = _complex_columns(8)
        np.testing.assert_array_equal(
            fourlap_poly(IMPLICIT, 8, 3.0) @ columns, fourlap_poly(IMPLICIT, [8], [3.0]) @ columns
        )


class TestTheImplicitLaplacianIsTheExplicitOne:
    """The FFT route against the closed-form matrices, and against the continuous operator."""

    @pytest.mark.parametrize('points', GRIDS)
    def test_action_adjoint_and_constants(self, points):
        reference = _dense(fourlap(points, _periods(points)))
        implicit = fourlap_poly(IMPLICIT, points, _periods(points))
        nvoxels = int(np.prod(points))
        columns = _complex_columns(nvoxels)
        tolerance = 1e-12 * np.abs(reference).max() * np.abs(columns).max()
        np.testing.assert_allclose(implicit @ columns, reference @ columns, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit.conj().T @ columns, reference.conj().T @ columns, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit @ np.ones((nvoxels, 1)), 0.0, rtol=0, atol=tolerance)

    @pytest.mark.parametrize(
        'npoints, extents, wavenumbers',
        [
            ([9], [3.0], [-3]),
            ([8, 9], [2.0, 5.0], [2, -1]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [1, -2, 3]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [2, 0, 0]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [0, 3, 0]),
            ([6, 7, 8], [1.5, 2.5, 4.0], [0, 0, 3]),
        ],
    )
    def test_a_product_of_modes_is_an_eigenfunction(self, npoints, extents, wavenumbers):
        implicit = fourlap_poly(IMPLICIT, npoints, extents)
        mode, eigenvalue = _mode(npoints, extents, wavenumbers)
        np.testing.assert_allclose(implicit @ mode, eigenvalue * mode, rtol=0, atol=1e-10 * max(1.0, abs(eigenvalue)))

    def test_one_point_has_no_laplacian(self):
        implicit = fourlap_poly(IMPLICIT, [1], [3.0])
        assert implicit.shape == (1, 1)
        np.testing.assert_array_equal(implicit @ np.array([[2.0 + 1.0j]]), np.zeros((1, 1)))

    def test_the_nyquist_mode_keeps_its_second_derivative(self):
        implicit = fourlap_poly(IMPLICIT, 8, 2 * np.pi)
        nyquist = (-1.0) ** np.arange(8)
        np.testing.assert_allclose(implicit @ nyquist, -16 * nyquist, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('points', GRIDS)
    def test_diffusion_by_exponential_action(self, points):
        spin_system = {
            'sys': {'enable': ['polyadic'], 'disable': [], 'output': 'hush'},
            'bas': {'formalism': 'zeeman-liouv'},
            'tols': {'prop_chop': 1e-12, 'small_matrix': 200, 'dense_matrix': 0.5},
        }
        reference = _dense(fourlap(points, _periods(points)))
        implicit = fourlap_poly(spin_system, points, _periods(points))
        columns = _complex_columns(int(np.prod(points)))
        observed = step(spin_system, 1j * implicit, columns, 0.01)
        np.testing.assert_allclose(observed, spl.expm(0.01 * reference) @ columns, rtol=0, atol=1e-10)


class TestTheInputChecks:
    """The refusals of the .m's grumble."""

    @pytest.mark.parametrize('system', [None, {}, {'sys': {}}, {'sys': {'enable': 'polyadic'}}])
    def test_a_system_without_an_option_list(self, system):
        with pytest.raises(ValueError, match='spin_system.sys.enable must be a list of option names'):
            fourlap_poly(system, [4, 5], [3.0, 4.0])

    @pytest.mark.parametrize(
        'npoints',
        [[], [2, 3, 4, 5], [0, 4], [2.5, 4], [np.nan, 4], [np.inf, 4], np.array([[4], [5]]), [True, True], 'ab'],
    )
    @pytest.mark.parametrize('system', [EXPLICIT, IMPLICIT])
    def test_grid_sizes(self, system, npoints):
        # A size that is not finite is refused before any arithmetic is tried on it, so numpy has nothing to warn of
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(ValueError, match='npoints must be a row of one to three finite positive integers'):
                fourlap_poly(system, npoints, [3.0, 4.0])

    @pytest.mark.parametrize(
        'extents', [[3.0], [3.0, 4.0, 5.0], [0.0, 4.0], [-1.0, 4.0], [np.nan, 4.0], [np.inf, 4.0], [3.0 + 1j, 4.0]]
    )
    @pytest.mark.parametrize('system', [EXPLICIT, IMPLICIT])
    def test_periods(self, system, extents):
        with pytest.raises(ValueError, match='extents must be a matching row of finite positive real periods'):
            fourlap_poly(system, [4, 5], extents)

    def test_a_row_array_is_a_row(self):
        columns = _complex_columns(20)
        from_rows = fourlap_poly(IMPLICIT, np.array([[4, 5]]), np.array([[3.0, 4.0]]))
        from_lists = fourlap_poly(IMPLICIT, [4, 5], [3.0, 4.0])
        np.testing.assert_array_equal(from_rows @ columns, from_lists @ columns)
