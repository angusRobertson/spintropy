"""Tests for `wave_basis`, which returns an orthonormalised waveform basis.

The orthogonalisation step is the whole subject here. It is
`scipy.linalg.orth`, whose column count is the rank of the raw functions.
Reduced `np.linalg.qr` always returns `min(m, n)` columns, so with it the
function's own linear-dependence guard could never fire. These tests hold the
behaviour in place from both sides -- the guard fires, and the column count
is the RANK rather than the shape.

The agreement with MATLAB itself is a measurement rather than a test; it needs
MATLAB and a reference matrix.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import wave_basis

BASES = ('sine_waves', 'cosine_waves', 'legendre')


@pytest.mark.parametrize('basis_type', BASES)
def test_columns_are_orthonormal(basis_type):
    """The point of the orthogonalisation step: B' * B is the identity."""
    basis = wave_basis(basis_type, 5, 64)
    assert basis.shape == (64, 5)
    np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-12)


@pytest.mark.parametrize('basis_type', BASES)
def test_the_basis_spans_what_was_asked_for(basis_type):
    """Orthonormalising may rotate the functions; it must not lose any of them.

    Compared as PROJECTORS rather than element by element, because the basis of
    a subspace is not unique -- `orth` and `qr` disagree elementwise while
    spanning the same space, and so do two LAPACK versions when a singular value
    is degenerate. The span is the part that is determined.
    """
    n_func, n_points = 5, 64
    basis = wave_basis(basis_type, n_func, n_points)

    # The raw functions, before orthogonalisation, as columns
    grid = np.linspace(-np.pi, np.pi, n_points)
    if basis_type == 'sine_waves':
        raw = np.array([np.sin((n + 1) * grid) for n in range(n_func)]).T
    elif basis_type == 'cosine_waves':
        raw = np.array([np.cos(n * grid) for n in range(n_func)]).T
    else:
        from scipy.special import legendre

        x = np.linspace(-1, 1, n_points)
        raw = np.array([legendre(n)(x) / np.linalg.norm(legendre(n)(x), 2) for n in range(n_func)]).T

    q, _ = np.linalg.qr(raw)
    np.testing.assert_allclose(basis @ basis.T, q @ q.T, atol=1e-12)


def test_a_linearly_dependent_request_is_refused():
    """The guard `wave_basis.m` carries, which reduced `qr` could not reach.

    On a five-point grid `cos(3x)` aliases onto `cos(x)`, so the four requested
    cosines have rank 3. MATLAB `orth` returns 3 columns and the `~=n_func`
    check fires; reduced `qr` returns 4 and it could not. MATLAB R2025b raises
    `basis is linearly dependent, reduce n_func` on this exact input.
    """
    with pytest.raises(ValueError, match='linearly dependent'):
        wave_basis('cosine_waves', 4, 5)


def test_the_column_count_is_the_rank_and_not_the_shape():
    """Why the guard can fire, stated as the property underneath it.

    This is the difference between the two orthogonalisations, isolated. A test
    on the guard alone would still pass if someone used `qr` and hard-coded
    a rank check beside it; this one says where the rank has to come from.
    """
    grid = np.linspace(-np.pi, np.pi, 5)
    raw = np.array([np.cos(n * grid) for n in range(4)]).T
    assert np.linalg.matrix_rank(raw) == 3
    assert np.linalg.qr(raw, mode='reduced')[0].shape[1] == 4

    import scipy.linalg as sla

    assert sla.orth(raw).shape[1] == 3


@pytest.mark.parametrize(
    'args',
    [
        # n_func below one
        (0, 32),
        # n_points below one
        (5, 0),
        # n_func not an integer
        (2.5, 32),
    ],
)
def test_grumble_refuses_bad_shapes(args):
    n_func, n_points = args
    with pytest.raises(ValueError):
        wave_basis('cosine_waves', n_func, n_points)


def test_an_unknown_basis_type_is_refused():
    with pytest.raises(ValueError, match='unrecognized basis function type'):
        wave_basis('bessel_waves', 5, 32)


class TestWholeNumberFloatCounts:
    """MATLAB's validation admits whole-number doubles for both counts, and the basis is the integers' exactly."""

    @pytest.mark.parametrize('basis_type', BASES)
    @pytest.mark.parametrize('as_float', [float, np.float64])
    def test_both_counts_as_floats_equal_the_integer_basis(self, basis_type, as_float):
        np.testing.assert_array_equal(
            wave_basis(basis_type, as_float(3), as_float(40)),
            wave_basis(basis_type, 3, 40),
        )

    def test_a_float_function_count_alone_equals_the_integer_basis(self):
        np.testing.assert_array_equal(wave_basis('sine_waves', 2.0, 40), wave_basis('sine_waves', 2, 40))

    def test_a_float_point_count_alone_equals_the_integer_basis(self):
        np.testing.assert_array_equal(wave_basis('sine_waves', 2, 40.0), wave_basis('sine_waves', 2, 40))

    def test_the_failing_call_returns_an_orthonormal_basis_of_the_asked_shape(self):
        basis = wave_basis('sine_waves', 2.0, 40)
        assert basis.shape == (40, 2)
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)

    def test_numpy_integers_still_work(self):
        np.testing.assert_array_equal(
            wave_basis('cosine_waves', np.int64(3), np.int64(40)),
            wave_basis('cosine_waves', 3, 40),
        )

    def test_a_fractional_point_count_is_still_refused(self):
        with pytest.raises(ValueError, match='n_points parameter must be a positive real integer'):
            wave_basis('sine_waves', 2, 40.5)


@pytest.mark.parametrize('smaller_value, columns', [(8e-16, 1), (1e-15, 1), (1.2e-15, 1), (1.4e-15, 2)])
def test_scipy_orth_uses_a_larger_tolerance_than_matlab(smaller_value, columns):
    """SciPy's tolerance is 2*eps*3 = 1.33e-15 here; MATLAB R2025b kept two columns at 1e-15 and at 1.2e-15."""

    assert sla.orth(np.diag([3.0, smaller_value])).shape[1] == columns
