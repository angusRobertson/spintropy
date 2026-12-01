"""Tests for kernel/utilities/expmint.py.

`expmint.m` requires A to be Hermitian and checks it with MATLAB's
`ishermitian`, an exact test of A == A' that works on a sparse A as it is.
This file pins `expmint()` to that check, and to the rest of the function:

  * a sparse A whose dense form could never be allocated passes the
    check without being densified. The two NOESY corpus examples hand
    expmint a sparse Liouvillian of dimension 164635 and 191893, whose
    dense copies would take 404 and 549 GiB. One test forbids `toarray`
    outright; another patches nothing and gives expmint an A whose dense
    copy would take 256 TiB, so a dense copy by any route fails, and it
    bounds what the call allocates by tracing it;
  * the check accepts and refuses exactly what `ishermitian` accepts and
    refuses. Every verdict below was measured in MATLAB R2025b,
    dense and sparse (the real diagonal sparse only), through
    `expmint.m` itself (its grumble, then its zero-B shortcut) and through
    `ishermitian`, and the two agreed on every input. An asymmetry of one
    part in 1e12 is refused, which a tolerance-based comparison would
    accept, and so is the smallest asymmetry a float64 can hold: one unit
    in the last place, or eps(0) in the imaginary part of a diagonal
    element. M + M' is exactly Hermitian, and is accepted;
  * the zero-argument shortcut counts nonzero values, as `nnz` does, so a
    sparse B that stores only zeros returns without an exponential;
  * the integral itself, against a closed form that does not go through
    expmint(): with A = U diag(a) U' and C = V diag(c) V', the integral of
    expm(-i*A*t)*B*expm(i*C*t) from 0 to T is U*((U'*B*V).*G)*V', where
    G(j,k) = (exp(i*(c(k)-a(j))*T)-1)/(i*(c(k)-a(j))), or T when c(k)=a(j).
"""

from __future__ import annotations

import sys
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, expmint

# Matrix containers the check must handle in the same way
CONTAINERS = [np.array, sps.csc_matrix, sps.csr_matrix, sps.csc_array]


@pytest.fixture(scope='module')
def spin_system():
    """A one-proton system; expmint only reads its tolerances and output settings."""

    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {})

    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


@pytest.fixture
def densify_forbidden(monkeypatch):
    """Make any densification of a csc_matrix fail loudly for one test."""

    def refuse_to_densify(*args, **kwargs):
        raise AssertionError('a sparse matrix was densified')

    monkeypatch.setattr(sps.csc_matrix, 'toarray', refuse_to_densify)
    monkeypatch.setattr(sps.csc_matrix, 'todense', refuse_to_densify)


def integral_by_eigendecomposition(A, B, C, T):
    """The closed form of the integral, from the eigensystems of A and C."""

    # Eigensystems of the two Hermitian generators
    a_eigvals, a_eigvecs = np.linalg.eigh(A)
    c_eigvals, c_eigvecs = np.linalg.eigh(C)

    # Elementwise integral of exp(i*(c(k)-a(j))*t) from 0 to T
    frequency = c_eigvals[np.newaxis, :] - a_eigvals[:, np.newaxis]
    resonant = frequency == 0
    safe_frequency = np.where(resonant, 1.0, frequency)
    kernel = np.where(resonant, T, (np.exp(1j * safe_frequency * T) - 1) / (1j * safe_frequency))

    # Back to the original basis
    return a_eigvecs @ ((a_eigvecs.conj().T @ B @ c_eigvecs) * kernel) @ c_eigvecs.conj().T


def random_hermitian(rng, dim):
    """A random complex matrix made Hermitian; M + M' is exactly Hermitian in floating point."""

    raw = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))

    return (raw + raw.conj().T) / 2


def as_dense(matrix):
    """A dense copy of a dense or sparse result."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def random_sparse_hermitian(rng, dim, stored_per_row):
    """M + M' for a random sparse complex M, as a dense array: exactly Hermitian in floating point.

    Entry by entry, the real parts are one sum taken in either order and the imaginary parts
    are two differences that are exact negatives of each other, so A == A' holds exactly.
    """

    # A random sparse complex M with a few stored entries per row
    rows = np.repeat(np.arange(dim), stored_per_row)
    cols = rng.integers(0, dim, size=dim * stored_per_row)
    vals = rng.standard_normal(dim * stored_per_row) + 1j * rng.standard_normal(dim * stored_per_row)
    random_matrix = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim)).toarray()

    return random_matrix + random_matrix.conj().T


def one_ulp_away_from_zero(value):
    """The float64 next to value, away from zero: MATLAB's value + sign(value)*eps(value)."""

    return np.nextafter(value, np.copysign(np.inf, value))


def with_one_ulp_of_asymmetry(hermitian, perturbation):
    """A copy of a Hermitian matrix whose conjugate symmetry is broken by the smallest possible step."""

    # Off-diagonal entries whose real and whose imaginary parts are nonzero
    perturbed = np.array(hermitian, dtype=complex)
    upper = np.triu(np.ones(perturbed.shape, dtype=bool), 1)
    row_re, col_re = np.argwhere(upper & (perturbed.real != 0))[0]
    row_im, col_im = np.argwhere(upper & (perturbed.imag != 0))[0]

    # One element moved by one unit in the last place, or a real diagonal made complex by eps(0)
    if perturbation == 'off-diagonal-real-part':
        entry = perturbed[row_re, col_re]
        perturbed[row_re, col_re] = complex(one_ulp_away_from_zero(entry.real), entry.imag)
    elif perturbation == 'off-diagonal-imaginary-part':
        entry = perturbed[col_im, row_im]
        perturbed[col_im, row_im] = complex(entry.real, one_ulp_away_from_zero(entry.imag))
    else:
        perturbed[0, 0] = complex(perturbed[0, 0].real, np.nextafter(0.0, 1.0))

    return perturbed


def test_a_sparse_a_too_large_to_densify_is_checked_as_it_is(spin_system, densify_forbidden):
    """Dimension 2**20: a dense complex copy would take 16 TiB."""

    # Real diagonal plus one Hermitian off-diagonal pair
    dim = 2**20
    rows = np.concatenate([np.arange(dim), [0, 1]])
    cols = np.concatenate([np.arange(dim), [1, 0]])
    vals = np.concatenate([np.arange(dim, dtype=complex), [1 + 2j, 1 - 2j]])
    A = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim))

    # An all-zero B takes expmint.m's zero argument shortcut right after the check
    B = sps.csc_matrix((dim, dim))
    R = expmint(spin_system, A, B, A, 1e-3)

    assert sps.issparse(R)
    assert R.shape == (dim, dim)
    assert R.nnz == 0


@pytest.mark.parametrize('container', CONTAINERS)
@pytest.mark.parametrize(
    'matrix',
    [
        pytest.param([[1, 1 + 2j], [1 - 2j, 2]], id='hermitian-complex'),
        pytest.param([[np.inf, 0], [0, 1]], id='inf-on-diagonal'),
        pytest.param([[2, 0], [0, 3]], id='real-diagonal'),
        pytest.param(np.zeros((0, 0)), id='empty'),
    ],
)
def test_what_ishermitian_accepts_is_accepted(spin_system, container, matrix):
    """MATLAB returns an all-zero sparse matrix for each, so expmint passed its check."""

    A = container(np.array(matrix, dtype=complex))
    R = expmint(spin_system, A, sps.csc_matrix(A.shape), A, 1)

    assert sps.issparse(R)
    assert R.shape == A.shape
    assert R.nnz == 0


@pytest.mark.parametrize('container', CONTAINERS)
@pytest.mark.parametrize(
    'matrix',
    [
        pytest.param([[1, 1 + 1e-12j], [1, 2]], id='imaginary-asymmetry-1e-12'),
        pytest.param([[1, 1 + 2j], [(1 - 2j) * (1 + 1e-12), 2]], id='relative-asymmetry-1e-12'),
        pytest.param([[1 + 1e-300j, 0], [0, 2]], id='complex-diagonal-1e-300'),
        pytest.param([[np.nan, 0], [0, 1]], id='nan-on-diagonal'),
    ],
)
def test_what_ishermitian_refuses_is_refused(spin_system, container, matrix):
    """MATLAB raises 'A matrix must be Hermitian.' for each of these."""

    A = container(np.array(matrix, dtype=complex))

    with pytest.raises(ValueError, match='A matrix must be Hermitian'):
        expmint(spin_system, A, sps.csc_matrix((2, 2)), A, 1)


@pytest.mark.parametrize('container', CONTAINERS)
def test_a_non_square_a_is_refused_as_not_hermitian(spin_system, container):
    """MATLAB's ishermitian is false for a 2x3 matrix, so expmint.m raises."""

    A = container(np.zeros((2, 3), dtype=complex))

    with pytest.raises(ValueError, match='A matrix must be Hermitian'):
        expmint(spin_system, A, sps.csc_matrix((2, 3)), A, 1)


def test_a_b_with_only_stored_zeros_takes_the_zero_shortcut(spin_system, monkeypatch):
    """expmint.m's nnz(B) counts nonzero values, so a stored zero does not count."""

    def refuse_to_propagate(*args, **kwargs):
        raise AssertionError('expmint exponentiated an auxiliary matrix for an all-zero B')

    monkeypatch.setattr(sys.modules[expmint.__module__], 'propagator', refuse_to_propagate)

    # One explicitly stored zero, which scipy counts in nnz
    B = sps.csc_matrix((np.zeros(1, dtype=complex), (np.array([0]), np.array([1]))), shape=(2, 2))
    assert B.nnz == 1
    A = sps.csc_matrix(np.diag([1.0, 2.0]).astype(complex))
    R = expmint(spin_system, A, B, A, 1)

    assert sps.issparse(R)
    assert R.shape == (2, 2)
    assert R.nnz == 0


@pytest.mark.parametrize('container', [np.array, sps.csc_matrix])
def test_the_integral_matches_its_closed_form(spin_system, container):
    """Random Hermitian A and C, random complex B, dense and sparse inputs."""

    rng = np.random.default_rng(20261027)
    dim = 4
    A = random_hermitian(rng, dim)
    C = random_hermitian(rng, dim)
    B = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    T = 0.7

    R = expmint(spin_system, container(A), container(B), container(C), T)

    np.testing.assert_allclose(as_dense(R), integral_by_eigendecomposition(A, B, C, T), rtol=0, atol=1e-8)


def test_resonant_elements_integrate_to_the_interval_length(spin_system):
    """With A = C diagonal, every diagonal element of R is B(j,j)*T."""

    generator = np.diag([1.0, -2.0, 3.5]).astype(complex)
    B = np.arange(1, 10, dtype=complex).reshape(3, 3)
    T = 0.25

    R = as_dense(expmint(spin_system, sps.csc_matrix(generator), sps.csc_matrix(B), sps.csc_matrix(generator), T))

    np.testing.assert_allclose(np.diag(R), np.diag(B) * T, rtol=0, atol=1e-8)
    np.testing.assert_allclose(R, integral_by_eigendecomposition(generator, B, generator, T), rtol=0, atol=1e-8)


def test_the_sweeps_failing_call_runs_without_a_dense_copy(spin_system):
    """The sweep's failing call, reduced: a sparse complex A whose dense copy cannot be allocated.

    In the corpus sweep the first Redfield integral of a NOESY example handed expmint a sparse
    complex Liouvillian of dimension 191893, and the Hermiticity check stopped with numpy's
    "Unable to allocate 549. GiB". Here A is a complex csc_matrix of dimension 2**22, whose dense
    copy would take 2**48 bytes (256 TiB), with a few thousand stored entries that reach its last
    row and column. The call must pass the check and return, allocating no more than a few copies
    of A's own arrays: at most 64 bytes for each column and each stored entry.
    """

    # A real diagonal every 1024 columns and Hermitian pairs mirrored across the antidiagonal
    dim = 2**22
    diagonal_positions = np.arange(0, dim, 1024)
    pair_rows = np.arange(0, dim // 2, 4096)
    pair_cols = dim - 1 - pair_rows
    pair_values = (pair_rows + 1) * (1 + 2j)
    rows = np.concatenate([diagonal_positions, pair_rows, pair_cols])
    cols = np.concatenate([diagonal_positions, pair_cols, pair_rows])
    vals = np.concatenate([diagonal_positions + 1.0 + 0j, pair_values, pair_values.conj()])
    A = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim))
    B = sps.csc_matrix((dim, dim))

    # Trace what the call allocates above what is already held
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        held_before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        R = expmint(spin_system, A, B, A, 1e-3)
        call_peak = tracemalloc.get_traced_memory()[1] - held_before
    finally:
        if not already_tracing:
            tracemalloc.stop()

    # The zero-B shortcut's all-zero sparse result, reached without a dense copy of A
    assert sps.issparse(R)
    assert R.shape == (dim, dim)
    assert R.nnz == 0
    assert call_peak < 64 * (dim + A.nnz)


@pytest.mark.parametrize('container', CONTAINERS)
def test_a_matrix_plus_its_conjugate_transpose_is_accepted(spin_system, container):
    """M + M' is exactly Hermitian, so ishermitian accepts it: MATLAB R2025b did, for a sparse M of dimension 300."""

    # An all-zero B takes expmint.m's zero argument shortcut right after the check
    rng = np.random.default_rng(20261027)
    hermitian = random_sparse_hermitian(rng, 300, 6)
    R = expmint(spin_system, container(hermitian), sps.csc_matrix(hermitian.shape), container(hermitian), 1)

    assert sps.issparse(R)
    assert R.nnz == 0


@pytest.mark.parametrize('container', CONTAINERS)
@pytest.mark.parametrize('perturbation', ['off-diagonal-real-part', 'off-diagonal-imaginary-part', 'diagonal-eps0'])
@pytest.mark.parametrize('size', ['2x2', '300x300'])
def test_an_asymmetry_of_one_unit_in_the_last_place_is_refused(spin_system, container, perturbation, size):
    """ishermitian tests A == A' exactly, so the smallest asymmetry a float64 can hold is refused.

    MATLAB R2025b refused each of these through expmint.m's own grumble, and ishermitian agreed:
    one off-diagonal real or imaginary part moved one unit in the last place away from zero, or
    eps(0) put into the imaginary part of a real diagonal element, of [2, 1+2i; 1-2i, 3] dense and
    sparse, and of M + M' for a random sparse M of dimension 300 (sparse, and dense for the real
    part). The 300-dimensional matrix here is numpy's, built the same way.
    """

    # The Hermitian matrix MATLAB was given, or one built the same way
    if size == '2x2':
        hermitian = np.array([[2, 1 + 2j], [1 - 2j, 3]])
    else:
        hermitian = random_sparse_hermitian(np.random.default_rng(20261027), 300, 6)
    perturbed = with_one_ulp_of_asymmetry(hermitian, perturbation)

    # The grumble refuses it before the zero argument shortcut is reached
    with pytest.raises(ValueError, match='A matrix must be Hermitian'):
        expmint(spin_system, container(perturbed), sps.csc_matrix(perturbed.shape), container(perturbed), 1)
