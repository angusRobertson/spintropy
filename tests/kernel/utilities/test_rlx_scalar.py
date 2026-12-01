"""Tests for kernel/utilities/rlx_scalar.py.

`rlx_scalar.m` requires H0 and H1 to be Hermitian and checks each with
MATLAB's `ishermitian`, an exact test of M == M' that works on a sparse
matrix as it is. This file pins `rlx_scalar` to that check, and to the integral
the function returns:

  * a sparse operand whose dense form could never be allocated passes the
    check without being densified. One test gives rlx_scalar a Hermitian
    operator whose dense copy would take 256 TiB, so a dense copy by any
    route fails, and bounds what the call allocates by tracing it; another
    hands it a matrix that fails the test the moment anything converts it
    to a dense array;
  * the check accepts and refuses exactly what `ishermitian` accepts and
    refuses, in either slot. The verdicts below were measured in MATLAB
    R2025b through `rlx_scalar.m` itself, dense and sparse, with one
    component of weight zero, which its loop skips, so the call returns
    right after its grumble; the one-ulp test names the two cases that
    were measured through `ishermitian` alone. An asymmetry of one part in
    1e12, or of one unit in the last place, is refused, which a
    tolerance-based comparison would accept;
  * every verdict, in either slot and in six storages, is the one that the
    definition of ishermitian, A == A' element by element and written out in
    Python, gives on a family of exactly Hermitian matrices and their smallest
    perturbations; and the check calls no toarray or todense on a sparse
    matrix of any public scipy class;
  * (H + H')/2, the symmetrisation the relaxation superoperator applies to
    both operators before it calls rlx_scalar, is exactly Hermitian in
    floating point, and is accepted;
  * the integral itself, against closed forms that do not go through
    `rlx_scalar`. With H0 = diag(a), the integral expmint takes has elements
    H1'(j,k)*(exp(z*T)-1)/z, where z = i*(a(k)-a(j)) - 1/tau_c and
    T = 2*tau_c*log(1/rlx_integration), and R is minus the weight times H1
    times it. The a(k) are H0's diagonal rounded to the grid 1e-2/T, because
    rlx_scalar.m integrates with clean_up(H0, 1e-2/T), which rounds every
    element to that grid.
"""

from __future__ import annotations

import importlib
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, rlx_scalar

# Matrix containers the check must handle in the same way
CONTAINERS = [np.array, sps.csc_matrix, sps.csr_matrix, sps.csc_array]

# One correlation function component of weight zero, which the loop skips
SKIPPED_COMPONENT = [[0.0, 1e-12]]

MESSAGE = 'H0 and H1 must be Hermitian square matrices'


@pytest.fixture(scope='module')
def spin_system():
    """A one-proton system; rlx_scalar and expmint only read its tolerances and output settings."""

    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {})

    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


class _UndensifiableCSR(sps.csr_matrix):
    """A csr_matrix that fails the test if anything converts it to a dense array."""

    def toarray(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')

    def todense(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')


def zeros_like(matrix):
    """An all-zero matrix of the same shape, sparse when the given one is."""

    return sps.csc_matrix(matrix.shape) if sps.issparse(matrix) else np.zeros(matrix.shape, dtype=complex)


def in_slot(slot, matrix):
    """The H0 and H1 arguments with the given matrix in one slot and zeros in the other."""

    return (matrix, zeros_like(matrix)) if slot == 'H0' else (zeros_like(matrix), matrix)


def rlx_scalar_with_one_operand(slot, matrix):
    """rlx_scalar with the given matrix in one slot, zeros in the other, and only a skipped component."""

    H0, H1 = in_slot(slot, matrix)

    return rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)


def as_dense(matrix):
    """A dense ndarray copy of a dense or sparse result."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def random_sparse_complex(rng, dim, stored_per_row):
    """A random sparse complex M with a few stored entries per row, as a dense array."""

    rows = np.repeat(np.arange(dim), stored_per_row)
    cols = rng.integers(0, dim, size=dim * stored_per_row)
    vals = rng.standard_normal(dim * stored_per_row) + 1j * rng.standard_normal(dim * stored_per_row)

    return sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim)).toarray()


def random_sparse_hermitian(rng, dim, stored_per_row):
    """M + M' for a random sparse complex M, as a dense array: exactly Hermitian in floating point."""

    random_matrix = random_sparse_complex(rng, dim, stored_per_row)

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


def round_half_away_from_zero(values):
    """MATLAB's round, which takes a tie away from zero where numpy's takes it to even."""

    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def scalar_integral_by_closed_form(frequencies, H1, weight, tau_c, rlx_integration):
    """-weight*H1*X, with X the integral expmint takes for H0 = diag(frequencies), element by element.

    rlx_scalar integrates with clean_up(H0, 1e-2/upper_limit), and clean_up.m rounds every element
    to that grid, as nonzero_tol*round((1/nonzero_tol)*A), so the frequencies are rounded first.
    """

    # The upper integration limit rlx_scalar sets from the accuracy goal
    upper_limit = 2 * tau_c * np.log(1 / rlx_integration)

    # The background frequencies on clean_up's grid
    nonzero_tol = 1e-2 / upper_limit
    frequencies = nonzero_tol * round_half_away_from_zero((1 / nonzero_tol) * frequencies)

    # Integral of exp(z*t) from 0 to upper_limit, with z = i*(a(k)-a(j)) - 1/tau_c
    exponent = 1j * (frequencies[np.newaxis, :] - frequencies[:, np.newaxis]) - 1 / tau_c
    kernel = (np.exp(exponent * upper_limit) - 1) / exponent

    return -weight * H1 @ (H1.conj().T * kernel)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
def test_a_sparse_operand_too_big_to_densify_is_checked_as_it_is(slot):
    """The failing call's pattern, reduced: a sparse complex operand whose dense copy cannot be allocated.

    The operator has dimension 2**22, so a dense complex copy would take 2**48 bytes (256 TiB),
    with a few thousand stored entries that reach its last row and column. The call must pass
    the check and return, allocating no more than a few copies of the operator's own arrays: at
    most 64 bytes for each column and each stored entry.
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
    hermitian = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim))
    H0, H1 = in_slot(slot, hermitian)

    # Trace what the call allocates above what is already held
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        held_before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        R = rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)
        call_peak = tracemalloc.get_traced_memory()[1] - held_before
    finally:
        if not already_tracing:
            tracemalloc.stop()

    # The all-zero sparse result of a call whose only component is skipped
    assert sps.issparse(R)
    assert R.shape == (dim, dim)
    assert R.nnz == 0
    assert call_peak < 64 * (dim + hermitian.nnz)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
def test_the_check_never_densifies_a_sparse_operand(slot):
    """ishermitian works on the stored entries, and so must `rlx_scalar`, at any dimension."""

    hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0 - 1.0j], [2.0 + 1.0j, -3.0]])))
    not_hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0], [0.0, -3.0]])))

    # The premise: the stand-in refuses to become dense
    with pytest.raises(AssertionError, match='converted to a dense array'):
        hermitian.toarray()

    R = rlx_scalar_with_one_operand(slot, hermitian)
    assert R.shape == (2, 2)
    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar_with_one_operand(slot, not_hermitian)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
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
def test_what_ishermitian_accepts_is_accepted(container, matrix, slot):
    """MATLAB's rlx_scalar returned for each of these, in either slot, so its grumble passed."""

    hermitian = container(np.array(matrix, dtype=complex))
    R = rlx_scalar_with_one_operand(slot, hermitian)

    assert R.shape == hermitian.shape
    assert np.count_nonzero(as_dense(R)) == 0


@pytest.mark.parametrize('slot', ['H0', 'H1'])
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
def test_what_ishermitian_refuses_is_refused(container, matrix, slot):
    """MATLAB's rlx_scalar raised 'H0 and H1 must be Hermitian square matrices.' for each, in either slot."""

    not_hermitian = container(np.array(matrix, dtype=complex))

    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar_with_one_operand(slot, not_hermitian)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize('container', CONTAINERS)
def test_a_non_square_operand_is_refused(container, slot):
    """ishermitian is false for a 2x3 matrix, so rlx_scalar.m raises its one message.

    The other slot holds a square zero, so the case in the H1 slot reaches H1's own check.
    """

    not_square = container(np.zeros((2, 3), dtype=complex))
    square_zero = container(np.zeros((2, 2), dtype=complex))
    H0, H1 = (not_square, square_zero) if slot == 'H0' else (square_zero, not_square)

    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize(
    'operand',
    [
        [[1.0, 0.0], [0.0, 1.0]],
        np.eye(2, dtype=bool),
        sps.csr_matrix(np.eye(2, dtype=bool)),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=object),
        np.array([['a', 'b'], ['b', 'a']]),
    ],
    ids=['list of lists', 'bool ndarray', 'bool csr_matrix', 'object ndarray', 'str ndarray'],
)
def test_an_operand_that_is_not_numeric_is_refused(operand, slot):
    """rlx_scalar.m refuses H0 or H1 when isnumeric is false, with its one message.

    MATLAB R2025b's rlx_scalar refused a logical eye(2), dense and sparse, a cell
    holding eye(2) and a char matrix, in either slot. Their Python counterparts are a
    nested list, boolean storage, and object and string arrays. The other slot holds
    a square zero.
    """

    square_zero = np.zeros((2, 2))
    H0, H1 = (operand, square_zero) if slot == 'H0' else (square_zero, operand)

    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.complex128])
def test_a_single_or_double_precision_operand_is_accepted(dtype, slot):
    """isnumeric is true for single and double precision matrices, so the grumble lets them through.

    MATLAB R2025b's rlx_scalar accepted single(eye(2)) and eye(2) in either slot.
    """

    operand = np.eye(2, dtype=dtype)
    square_zero = np.zeros((2, 2))
    H0, H1 = (operand, square_zero) if slot == 'H0' else (square_zero, operand)

    R = rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)

    assert R.shape == (2, 2)


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize('container', CONTAINERS)
@pytest.mark.parametrize('perturbation', ['off-diagonal-real-part', 'off-diagonal-imaginary-part', 'diagonal-eps0'])
@pytest.mark.parametrize('size', ['2x2', '300x300'])
def test_an_asymmetry_of_one_unit_in_the_last_place_is_refused(size, perturbation, container, slot):
    """ishermitian tests M == M' exactly, so the smallest asymmetry a float64 can hold is refused.

    MATLAB R2025b's rlx_scalar refused each perturbation of [2, 1+2i; 1-2i, 3], dense and sparse,
    and the real-part one of M + M' for a random sparse M of dimension 300, dense and sparse. The
    300-dimensional imaginary-part and diagonal cases were not run through rlx_scalar.m;
    ishermitian, which its grumble calls, refused both on a sparse M + M' of dimension 300. The
    300-dimensional matrix here is numpy's, built the same way.
    """

    # The Hermitian matrix MATLAB was given, or one built the same way
    if size == '2x2':
        hermitian = np.array([[2, 1 + 2j], [1 - 2j, 3]])
    else:
        hermitian = random_sparse_hermitian(np.random.default_rng(20261028), 300, 6)
    perturbed = container(with_one_ulp_of_asymmetry(hermitian, perturbation))

    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar_with_one_operand(slot, perturbed)


@pytest.mark.parametrize('container', CONTAINERS)
def test_the_symmetrisation_relaxation_applies_is_accepted(container):
    """relaxation() passes (H0 + H0')/2 and (H1 + H1')/2, which are exactly Hermitian in floating point.

    Entry by entry, the real parts are one sum taken in either order and the imaginary parts are
    two differences that are exact negatives of each other. Halving keeps both relations: it is
    exact unless the result is subnormal, and where it rounds, IEEE rounding treats a value and
    its negative alike. MATLAB R2025b's rlx_scalar accepted (N + N')/2 for a random sparse
    complex N of dimension 300, dense and sparse.
    """

    # Two random complex operators that are not Hermitian, symmetrised in their own storage as relaxation() does
    rng = np.random.default_rng(20261028)
    raw = [container(random_sparse_complex(rng, 300, 6)) for _ in range(2)]
    assert not np.array_equal(as_dense(raw[0]), as_dense(raw[0]).conj().T)
    H0, H1 = ((matrix + matrix.conj().T) / 2 for matrix in raw)

    R = rlx_scalar({}, H0, H1, SKIPPED_COMPONENT)

    assert R.shape == (300, 300)


@pytest.mark.parametrize('container', CONTAINERS)
def test_the_symmetrisation_is_accepted_where_halving_rounds(container):
    """Halving a subnormal number can round, and (H + H')/2 is still exactly Hermitian when it does.

    IEEE rounding treats a value and its negative alike, so the halved imaginary parts of (j,k)
    and (k,j) stay exact negatives of each other.
    """

    # Three times the smallest subnormal number, whose half is not representable
    tiny = 3 * np.nextafter(0.0, 1.0)
    assert (tiny / 2) * 2 != tiny

    # An operator that is not Hermitian, symmetrised in its own storage; both off-diagonal halvings round
    raw = container(np.array([[0.0, tiny + 1j * tiny], [0.0, 0.0]]))
    symmetrised = (raw + raw.conj().T) / 2
    assert as_dense(symmetrised)[0, 1].real * 2 != tiny
    assert as_dense(symmetrised)[1, 0].imag * 2 != -tiny

    R = rlx_scalar({}, symmetrised, symmetrised, SKIPPED_COMPONENT)

    assert R.shape == (2, 2)


@pytest.mark.parametrize('container', [np.array, sps.csc_matrix])
def test_the_scalar_integral_with_a_zero_background_hamiltonian(spin_system, container):
    """With H0 = 0 and H1 = sigma_x, R = -weight*tau_c*(1 - rlx_integration**2) times the unit matrix."""

    # The accuracy goal sets the upper integration limit
    local_system = dict(spin_system)
    local_system['tols'] = dict(spin_system['tols'], rlx_integration=1e-5)
    tau_c = 1e-3
    H0 = container(np.zeros((2, 2), dtype=complex))
    H1 = container(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))

    R = rlx_scalar(local_system, H0, H1, [[2.0, tau_c]])

    expected = -2.0 * tau_c * (1 - 1e-5**2) * np.eye(2)
    np.testing.assert_allclose(as_dense(R), expected, rtol=0, atol=1e-7 * np.abs(expected).max())


@pytest.mark.parametrize('container', [np.array, sps.csc_matrix])
def test_the_scalar_integral_matches_its_closed_form(spin_system, container):
    """H0 diagonal, H1 a random Hermitian matrix, two components; the reference never calls `rlx_scalar`."""

    # The accuracy goal sets the upper integration limit
    local_system = dict(spin_system)
    local_system['tols'] = dict(spin_system['tols'], rlx_integration=1e-5)

    # Frequencies far above the clean-up threshold of 1e-2/upper_limit, and an exactly Hermitian H1
    frequencies = np.array([100.0, -250.0, 40.0])
    rng = np.random.default_rng(20261028)
    raw = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    H1 = 30.0 * (raw + raw.conj().T) / 2
    components = [[0.7, 1e-3], [0.3, 4e-3]]

    R = rlx_scalar(local_system, container(np.diag(frequencies).astype(complex)), container(H1), components)

    expected = sum(scalar_integral_by_closed_form(frequencies, H1, weight, tau_c, 1e-5) for weight, tau_c in components)
    np.testing.assert_allclose(as_dense(R), expected, rtol=0, atol=1e-7 * np.abs(expected).max())


# --------------------------------------------------------------------------
# The verdict is the definition of ishermitian, and nothing is made dense
# --------------------------------------------------------------------------

# Every public scipy sparse class, matrices and arrays alike, whose conversions to dense are recorded
ALL_SPARSE_CLASSES = [
    sps.bsr_matrix,
    sps.coo_matrix,
    sps.csc_matrix,
    sps.csr_matrix,
    sps.dia_matrix,
    sps.dok_matrix,
    sps.lil_matrix,
    sps.bsr_array,
    sps.coo_array,
    sps.csc_array,
    sps.csr_array,
    sps.dia_array,
    sps.dok_array,
    sps.lil_array,
]

# The storages each matrix of the definition family is handed over in
DEFINITION_CONTAINERS = [np.array, sps.csr_matrix, sps.csc_matrix, sps.coo_matrix, sps.csr_array, sps.csc_array]


def ishermitian_by_definition(matrix):
    """MATLAB's ishermitian(A) from its definition, A == A', compared one element at a time.

    The elements are compared as Python complex numbers, so the reference shares no code with
    `rlx_scalar`. NaN is unequal to itself, as in MATLAB, and a matrix that is not square is not Hermitian.
    """

    dense = np.asarray(matrix, dtype=complex)
    if dense.shape[0] != dense.shape[1]:
        return False

    return all(
        complex(dense[row, col]) == complex(dense[col, row]).conjugate()
        for row in range(dense.shape[0])
        for col in range(dense.shape[0])
    )


def hermitian_matrices_and_their_smallest_perturbations():
    """Exactly Hermitian matrices, and copies of them broken by the smallest step a float64 can take.

    Each perturbation moves one element on or above the diagonal, or its mirror image below it, by
    one unit in the last place, or gives a diagonal element an imaginary part of the smallest
    subnormal number; a tolerance-based comparison accepts every one of them. Complex symmetric and
    anti-Hermitian matrices, a NaN, an infinity, the empty matrix and a matrix that is not square
    complete the family. Every matrix is dense here; each test chooses the storage.
    """

    rng = np.random.default_rng(1028)
    family: list[np.ndarray] = [np.zeros((0, 0), dtype=complex), rng.standard_normal((2, 3)) + 0j]
    for dim in (1, 2, 3, 6, 9):
        # A random complex matrix with about half its elements zero, and its exactly Hermitian forms
        raw = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        raw[rng.random((dim, dim)) < 0.5] = 0
        hermitian = raw + raw.conj().T
        family += [hermitian, (raw + raw.conj().T) / 2, hermitian.real + 0j, np.diag(np.diag(hermitian))]

        # The transpose without the conjugate, and the conjugate transpose with a change of sign
        family += [raw + raw.T, 1j * hermitian]

        # NaN, which is unequal to itself, and infinity, which is equal to itself
        with_nan = hermitian.copy()
        with_nan[dim - 1, dim - 1] = np.nan
        with_infinity = hermitian.copy()
        with_infinity[0, 0] = np.inf
        family += [with_nan, with_infinity]

        # Each element on or above the diagonal, or its mirror image, moved by the smallest possible step
        for row in range(dim):
            for col in range(row, dim):
                perturbed = hermitian.copy()
                upper = perturbed[row, col]
                lower = perturbed[col, row]
                if row == col:
                    perturbed[row, col] = complex(upper.real, np.nextafter(0.0, rng.choice([-1.0, 1.0])))
                elif rng.random() < 0.5:
                    perturbed[row, col] = complex(np.nextafter(upper.real, np.inf), upper.imag)
                else:
                    perturbed[col, row] = complex(lower.real, np.nextafter(lower.imag, -np.inf))
                family.append(perturbed)

    return family


@pytest.fixture
def dense_conversions(monkeypatch):
    """Records each toarray and todense call on any public scipy sparse class, by the class of the matrix."""

    calls: list[str] = []
    for sparse_class in ALL_SPARSE_CLASSES:
        for method_name in ('toarray', 'todense'):
            # A stand-in that records the call and then converts as the original does
            def recording(self, *args, _original=getattr(sparse_class, method_name), _name=method_name, **kwargs):
                calls.append(f'{type(self).__name__}.{_name}')
                return _original(self, *args, **kwargs)

            monkeypatch.setattr(sparse_class, method_name, recording)

    return calls


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize('container', DEFINITION_CONTAINERS)
def test_each_verdict_is_the_definition_of_ishermitian_element_by_element(container, slot):
    """rlx_scalar accepts an operand exactly when A == A' holds for every element, in either slot.

    The reference is the definition itself, not a verdict recorded from `rlx_scalar`. Catches: a
    tolerance such as np.allclose's, which accepts all 76 smallest perturbations; A.T in place of
    A', which accepts the complex symmetric matrices and the complex diagonals; a check of H0
    alone; and NaN taken to be equal to itself.
    """

    family = hermitian_matrices_and_their_smallest_perturbations()

    # The premise: the family holds many matrices that a tolerance accepts and the definition refuses
    tolerated = [
        matrix for matrix in family if matrix.shape[0] == matrix.shape[1] and np.allclose(matrix, matrix.conj().T)
    ]
    assert sum(not ishermitian_by_definition(matrix) for matrix in tolerated) >= 76

    # rlx_scalar's verdict on each matrix, set against the definition's
    disagreements: list[tuple[int, bool]] = []
    for index, matrix in enumerate(family):
        try:
            rlx_scalar_with_one_operand(slot, container(matrix))
            accepted = True
        except ValueError as error:
            assert MESSAGE in str(error)
            accepted = False
        if accepted != ishermitian_by_definition(matrix):
            disagreements.append((index, accepted))

    assert disagreements == []


@pytest.mark.parametrize('slot', ['H0', 'H1'])
@pytest.mark.parametrize('container', [sps.csr_matrix, sps.csc_matrix, sps.coo_matrix, sps.csr_array, sps.csc_array])
def test_the_check_converts_no_sparse_matrix_to_dense(dense_conversions, container, slot):
    """No toarray or todense is called on any sparse matrix while the operands are checked.

    The record covers every public sparse class, so it sees a conversion of the operand, of the
    all-zero operand in the other slot, and of any transpose or comparison made on the way.
    Catches: a dense copy of the operand, a dense copy of the conjugate transpose
    alone, and a dense copy compared exactly, whose verdicts are all right.
    """

    hermitian = container(np.array([[1.0, 2.0 - 1.0j, 0.0], [2.0 + 1.0j, -3.0, 0.5j], [0.0, -0.5j, 4.0]]))
    not_hermitian = container(np.array([[1.0, 2.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 4.0]]))

    # The premise: a conversion of this storage is recorded
    hermitian.toarray()
    assert f'{type(hermitian).__name__}.toarray' in dense_conversions
    dense_conversions.clear()

    # One operand accepted and one refused, with nothing converted
    R = rlx_scalar_with_one_operand(slot, hermitian)
    with pytest.raises(ValueError, match=MESSAGE):
        rlx_scalar_with_one_operand(slot, not_hermitian)

    assert R.shape == (3, 3)
    assert dense_conversions == []


@pytest.mark.parametrize('container', [np.array, sps.csc_matrix, sps.csr_matrix])
def test_a_zero_background_hamiltonian_gives_minus_tau_c_times_h1_squared(spin_system, container):
    """With H0 = 0 the integrand is H1'*exp(-t/tau_c), so R = -sum(weight*tau_c)*(1 - rlx_integration**2)*H1*H1'.

    H1 = M + M' for a random sparse complex M of dimension 40 is exactly Hermitian, so an exact
    check and a tolerant one both accept it and give the same value. The reference never calls
    `rlx_scalar`.
    """

    # The accuracy goal sets the upper integration limit
    local_system = dict(spin_system)
    local_system['tols'] = dict(spin_system['tols'], rlx_integration=1e-5)

    # An exactly Hermitian, sparse modulation and two correlation function components
    H1 = random_sparse_hermitian(np.random.default_rng(1028), 40, 3)
    components = [[0.7, 1e-3], [0.3, 4e-3]]
    assert ishermitian_by_definition(H1)

    R = rlx_scalar(local_system, container(np.zeros((40, 40), dtype=complex)), container(H1), components)

    expected = -sum(weight * tau_c for weight, tau_c in components) * (1 - 1e-5**2) * (H1 @ H1.conj().T)
    np.testing.assert_allclose(as_dense(R), expected, rtol=0, atol=1e-7 * np.abs(expected).max())


@pytest.mark.parametrize(
    'component',
    [
        np.array([True, False]),
        [None, 1e-12],
        np.array([[0.0, 1e-12], [0.0, 1e-12]]),
        np.array(['a', 'b']),
        np.array([1.0, 2.0, 3.0]),
        [1.0, np.array([1e-3])],
    ],
    ids=['boolean', 'None entry', '2-by-2 array', 'string', 'three elements', 'ragged'],
)
def test_a_component_that_is_not_a_numeric_pair_is_refused_with_the_one_message(component):
    """rlx_scalar.m refuses a component whose isnumeric or numel(.) == 2 test fails, with one message.

    The component is the array the caller wrote, so boolean, object and string storage and a
    two-dimensional array are all refused with the same message.
    """

    square_zero = np.zeros((2, 2))

    with pytest.raises(ValueError, match='tau_c_array must be a list of'):
        rlx_scalar({}, square_zero, square_zero, [component])


def _system_and_operands(spin_system):
    """A nonzero background, so that the upper integration limit reaches the answer."""

    local_system = dict(spin_system)
    local_system['tols'] = dict(spin_system['tols'], rlx_integration=1e-5)
    H0 = np.diag([0.5, -0.5]).astype(complex)
    H1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    return local_system, H0, H1


@pytest.mark.parametrize(
    'dtype, pair',
    [
        (np.int32, (2, 3)),
        (np.int64, (2, 3)),
        (np.uint8, (2, 3)),
        (np.uint8, (1, 200)),
        (np.int16, (1, 20000)),
    ],
    ids=['int32', 'int64', 'uint8', 'uint8 that would wrap', 'int16 that would wrap'],
)
def test_an_integer_component_is_read_as_the_double_a_caller_wrote(spin_system, dtype, pair):
    """An integer pair is accepted, and R is what the same pair written as doubles gives.

    Stored as integers, 2 * tau_c wraps in uint8 at 200 and in int16 at 20000, and the upper
    integration limit then moves or turns negative.
    """

    local_system, H0, H1 = _system_and_operands(spin_system)

    from_integers = rlx_scalar(local_system, H0, H1, [np.array(pair, dtype=dtype)])
    from_doubles = rlx_scalar(local_system, H0, H1, [np.array(pair, dtype=float)])

    np.testing.assert_array_equal(from_integers, from_doubles)


@pytest.mark.parametrize(
    'component',
    [np.array([1.0 + 0j, 1e-3 + 0j]), [1.0 + 0j, 1e-3 + 0j]],
    ids=['array', 'list'],
)
def test_a_complex_stored_pair_with_a_nonzero_weight_is_read_as_doubles(spin_system, component):
    """A nonzero weight reaches the body, which reads the pair by value as the grumble does."""

    local_system, H0, H1 = _system_and_operands(spin_system)

    from_complex = rlx_scalar(local_system, H0, H1, [component])
    from_doubles = rlx_scalar(local_system, H0, H1, [[1.0, 1e-3]])

    np.testing.assert_array_equal(from_complex, from_doubles)


@pytest.mark.parametrize(
    'component',
    [np.array([1.0 + 0j, -1e-3 + 0j]), [1.0 + 0j, -1e-3 + 0j], np.array([1, -1], dtype=np.int16)],
    ids=['complex array', 'complex list', 'integer array'],
)
def test_a_negative_correlation_time_is_refused_whatever_its_storage(component):
    """The sign is tested on the value, so storage does not change which message a negative time gets."""

    square_zero = np.zeros((2, 2))

    with pytest.raises(ValueError, match='correlation times in tau_c_array must be non-negative'):
        rlx_scalar({}, square_zero, square_zero, [component])


def test_a_float32_pair_reaches_the_body_as_it_was_stored(spin_system, monkeypatch):
    """Only integer and complex storage is read as doubles, so a float32 pair gives what it gave.

    The shift 1j / tau_c is where the two readings part: complex64 on the stored float32,
    and a different number on its double.
    """

    module = importlib.import_module('spintropy.kernel.utilities.rlx_scalar')
    real_expmint = module.expmint
    shifts = []

    def recording_expmint(system, h0_clean, h1_dag, shifted, upper_limit):
        shifts.append(shifted - h0_clean)
        return real_expmint(system, h0_clean, h1_dag, shifted, upper_limit)

    monkeypatch.setattr(module, 'expmint', recording_expmint)
    local_system, H0, H1 = _system_and_operands(spin_system)
    pair = np.array([1.0, 1e-3], dtype=np.float32)

    rlx_scalar(local_system, H0, H1, [pair])

    assert shifts[0][0, 0] == 1j / pair[1]
    assert shifts[0][0, 0] != 1j / float(pair[1])


def test_a_component_with_a_zero_imaginary_part_is_accepted_by_value():
    """A component stored complex with every imaginary part zero is real by value, so it is not refused."""

    square_zero = np.zeros((2, 2))

    R = rlx_scalar({}, square_zero, square_zero, [np.array([0j, 1e-12])])

    assert R.shape == (2, 2)


def scalar_fixture(spin_system):
    """A sparse zero H0 and a sparse H1 whose square is the unit matrix, at a tolerance of 1e-5."""

    local_system = {**spin_system, 'tols': {**spin_system['tols'], 'rlx_integration': 1e-5}}
    return local_system, sps.csc_matrix((2, 2)), sps.csc_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))


def test_a_sparse_accumulator_minus_a_dense_term_is_a_plain_array(spin_system):
    """A sparse matrix minus a dense array is an np.matrix; rlx_scalar.m's sparse(0)-full is a full matrix."""

    local_system, H0, H1 = scalar_fixture(spin_system)

    R = rlx_scalar(local_system, H0, H1, [[2, 1e-3]])

    assert type(R) is np.ndarray
    assert R.shape == (2, 2)
    # rlx_scalar.m gave -0.002 on this diagonal and zero off it (R2025b)
    np.testing.assert_allclose(R, -0.002 * np.eye(2), rtol=0, atol=1e-12)


def test_two_components_are_a_plain_array_with_the_sum_of_their_values(spin_system):
    """The accumulator is an np.matrix after the first component, which the second keeps."""

    local_system, H0, H1 = scalar_fixture(spin_system)

    R = rlx_scalar(local_system, H0, H1, [[2, 1e-3], [1, 1e-3]])

    assert type(R) is np.ndarray
    np.testing.assert_allclose(R, -0.003 * np.eye(2), rtol=0, atol=1e-12)


def test_dense_operands_give_the_same_plain_array(spin_system):
    """An input that has always worked: a dense accumulator minus a dense term."""

    local_system, H0, H1 = scalar_fixture(spin_system)

    from_dense = rlx_scalar(local_system, H0.toarray(), H1.toarray(), [[2, 1e-3]])

    assert type(from_dense) is np.ndarray
    np.testing.assert_array_equal(from_dense, rlx_scalar(local_system, H0, H1, [[2, 1e-3]]))
