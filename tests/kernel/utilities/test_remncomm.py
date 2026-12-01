"""Contract tests for src/spintropy/kernel/utilities/remncomm.py.

`remncomm` takes the eigenvalues of B as a third argument and keeps every
element of A, in the eigenbasis of B, whose two eigenvalues agree to within
`100*numel(EvalB)*eps(max(EvalB)-min(EvalB))` -- including the ones that link
two eigenvectors of the SAME eigenvalue. Any operator supported inside a
degenerate eigenspace of B commutes with B, so a diag-only body,
`EvB*diag(diag(EvB'*A*EvB))*EvB'`, gives too small an answer, and for a
degenerate B one that depends on which eigenvector basis the eigensolver
returned.

Every upstream oracle case (`test_lowlevel_utilities_suite`) uses `EvecB = eye`,
so none of them can see the rotation into and out of the eigenbasis. The
nontrivial-eigenbasis tests below are what check the conjugations and their
order, against the projector sum `sum_k P_k A P_k`, which is the definition the
`.m`'s header states.

Each test names the wrong implementation it exists to catch. The tolerance
boundaries were also run through MATLAB R2026a's `remncomm.m` on the same
inputs, and agree there.
"""

from __future__ import annotations

import re
import tracemalloc
import warnings
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import remncomm

# numpy.matrix is deprecated and constructing one warns. It still reaches
# remncomm from the example's second call site (Theme BBBBB), so it is built
# here on purpose; silence the notice for this module only.
pytestmark = pytest.mark.filterwarnings('ignore::PendingDeprecationWarning')

EVALB_MSG = 'EvalB must be a finite real floating-point column vector with as many elements as EvecB has columns.'
SPREAD_MSG = 'the spread of EvalB must be representable in floating point.'
EVECB_MSG = 'EvecB must be a square array of column vectors.'
A_MSG = 'A must be a Hermitian matrix.'

# The two Hermitian operators of the upstream oracle
H2 = np.array([[2.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
H3 = np.array([[2.0, 1.0 + 2j, 3.0], [1.0 - 2j, 5.0, 1j], [3.0, -1j, 1.0]])

# H3's part that commutes with diag(e, e, f), and with diag(e, f, g)
BLOCK3 = np.array([[2.0, 1.0 + 2j, 0.0], [1.0 - 2j, 5.0, 0.0], [0.0, 0.0, 1.0]])
DIAG3 = np.diag(np.diag(H3))

# One unit in the last place of 1.0, which is also eps(1.5)
ULP1 = 2.0**-52


def _dense(x: Any) -> np.ndarray:
    """Densify a result of any of the three types remncomm can return."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _assert_equal_to_roundoff(observed: Any, reference: np.ndarray, tol: float = 1e-15) -> None:
    """Absolute-plus-relative agreement, the form test_close uses."""
    error = np.linalg.norm(_dense(observed) - reference)
    assert error <= tol + tol * max(1.0, float(np.linalg.norm(reference))), error


def _planted_system() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """B = U diag(-1, -1, 2, 3) U^H in a random unitary basis, its eigh output, and a random Hermitian A."""
    rng = np.random.default_rng(20260921)
    U, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    planted = np.array([-1.0, -1.0, 2.0, 3.0])
    B = U @ np.diag(planted) @ U.conj().T
    B = (B + B.conj().T) / 2
    w, V = np.linalg.eigh(B)
    A0 = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    A = (A0 + A0.conj().T) / 2
    return U, B, w, V, A, planted


def _projector_sum(U: np.ndarray, A: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """sum_k P_k A P_k, with P_k spanned by the columns of U in group k."""
    total = np.zeros_like(A)
    for group in groups:
        P = U[:, group] @ U[:, group].conj().T
        total = total + P @ A @ P
    return total


# --------------------------------------------------------------------------
# The elements that link two eigenvectors of one eigenvalue
# --------------------------------------------------------------------------


def test_upstream_commit_probe():
    """Upstream's probe of a degenerate B: B=diag([1 1 2]), A=[0 3 1;3 0 1;1 1 0].

    Catches: a diag-only body, which upstream measured 4.2426 away.
    """
    A = np.array([[0.0, 3.0, 1.0], [3.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    C = remncomm(A, np.eye(3), np.array([1.0, 1.0, 2.0]))
    _assert_equal_to_roundoff(C, np.array([[0.0, 3.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))


def test_a_degeneracy_split_by_roundoff_is_merged():
    """1e6 and 1e6+1e-9 differ by 9 ulp of 1e6, far inside 300 ulp of the 1e6 spread.

    Catches: exact equality in place of the tolerance, and a constant
    `np.finfo(float).eps` in place of `np.spacing(spread)`. The upstream oracle's
    `[1;1;2]` is exactly degenerate, so it cannot catch either.
    """
    C = remncomm(H3, np.eye(3), np.array([1e6, 1e6 + 1e-9, 2e6]))
    _assert_equal_to_roundoff(C, BLOCK3)


@pytest.mark.parametrize(
    ('splitting_ulp', 'expected'),
    [(300, BLOCK3), (301, DIAG3)],
    ids=['300-ulp-merged', '301-ulp-kept-apart'],
)
def test_the_tolerance_boundary_is_inclusive_and_scales_with_n(splitting_ulp, expected):
    """With n=3 and a spread of 1.0 the tolerance is exactly 100*3*2^-52.

    Catches: `<` for `<=` (300 would not merge), `100*eps` without `numel`
    (300 would not merge), and a factor above 100*n (301 would merge).
    """
    C = remncomm(H3, np.eye(3), np.array([0.0, splitting_ulp * ULP1, 1.0]))
    _assert_equal_to_roundoff(C, expected)


@pytest.mark.parametrize(
    ('splitting_ulp', 'expected'),
    [(300, BLOCK3), (400, DIAG3)],
    ids=['300-ulp-merged', '400-ulp-kept-apart'],
)
def test_the_tolerance_is_the_spacing_of_the_spread_not_a_relative_eps(splitting_ulp, expected):
    """A spread of 1.5 has the same spacing as 1.0, so the tolerance is still 300 ulp of 1.0.

    Catches: `np.finfo(float).eps * spread`, whose tolerance here is 450 ulp and
    merges the 400-ulp pair. At a spread of 1.0 the two are identical.
    """
    C = remncomm(H3, np.eye(3), np.array([0.0, splitting_ulp * ULP1, 1.5]))
    _assert_equal_to_roundoff(C, expected)


def test_the_tolerance_follows_the_spread_not_the_size_of_the_eigenvalues():
    """[1000, 1000 + eps(1000), 1001] has a spread of 1.0, so its tolerance is 300 ulp of 1.0.

    That is below one ulp of 1000, so the one-ulp pair is kept apart, and
    MATLAB R2026a keeps it apart too (measured). Catches:
    `np.spacing(max(abs(EvalB)))`, whose tolerance here is 300 ulp of 1000 and
    merges the pair. Without this case, only the oracle's `shifted spectrum`
    catches that tolerance.
    """
    C = remncomm(H3, np.eye(3), np.array([1000.0, 1000.0 + 2.0**-43, 1001.0]))
    _assert_equal_to_roundoff(C, DIAG3)


@pytest.mark.parametrize(
    ('EvalB', 'expected'),
    [
        ([1.0, 1.0 + 2.0**-23, 2.0], BLOCK3),
        ([0.0, 300 * 2.0**-23, 1.0], BLOCK3),
        ([0.0, 301 * 2.0**-23, 1.0], DIAG3),
    ],
    ids=['1-float32-ulp-merged', '300-float32-ulp-merged', '301-float32-ulp-kept-apart'],
)
def test_single_precision_eigenvalues_get_a_single_precision_tolerance(EvalB, expected):
    """A float32 EvalB with a spread of 1.0 has the float32 tolerance 100*3*2^-23.

    MATLAB R2026a's `single` does the same (measured: `class(tol)` is `single`,
    and all three cases give the answer expected here). Catches: upcasting EvalB
    to float64 before the mask, and casting the spread to float64 inside
    `np.spacing`. Either gives the float64 tolerance 100*3*2^-52, which keeps
    the first two pairs apart. `test_single_precision_eigenvalues_are_accepted`
    uses an exactly degenerate pair, so it checks only that float32 is
    accepted and cannot catch either.
    """
    C = remncomm(H3, np.eye(3), np.array(EvalB, dtype=np.float32))
    _assert_equal_to_roundoff(C, expected)


@pytest.mark.parametrize(
    ('splitting', 'expected'),
    [(2.0**-45, BLOCK3), (2.0**-40, DIAG3)],
    ids=['2^-45-merged', '2^-40-kept-apart'],
)
def test_the_spread_is_taken_over_signed_eigenvalues(splitting, expected):
    """[-1, -1 + s, 1] has a spread of 2.0, so its tolerance is 100*3*2^-51 = 1.33e-13.

    A splitting of 2^-45 (2.8e-14) is merged and one of 2^-40 (9.1e-13) is
    kept apart, and MATLAB R2026a does the same (measured). Catches: the
    spread taken over `abs(EvalB)`, which is 2^-45 here and gives a tolerance
    far too small to merge the first pair. Every other boundary case has
    non-negative eigenvalues, and the planted system's 4.4e-16 splitting is
    merged by both spreads, so none of those cases can catch it.
    """
    C = remncomm(H3, np.eye(3), np.array([-1.0, -1.0 + splitting, 1.0]))
    _assert_equal_to_roundoff(C, expected)


@pytest.mark.parametrize(
    ('EvalB', 'expected'),
    [([300 * ULP1, 0.0, 1.0], BLOCK3), ([301 * ULP1, 0.0, 1.0], DIAG3)],
    ids=['unsorted-300-ulp-merged', 'unsorted-301-ulp-kept-apart'],
)
def test_the_spread_is_max_minus_min_whatever_the_order(EvalB, expected):
    """[300*2^-52, 0, 1] is not sorted, and its spread is max-min = 1.0, so the tolerance is 300 ulp of 1.0.

    The header lets EvalB come in the order of EvecB's columns, which need not
    be sorted. MATLAB R2026a merges the 300-ulp pair and keeps the 301-ulp pair
    apart (measured). Catches: the spread read off the end points,
    `EvalB[-1] - EvalB[0]` or its `abs`. Here that is 1 - 300*2^-52, whose
    spacing is half that of 1.0, so the pair is kept apart. Every other
    boundary case passes a sorted EvalB, where the end points give max-min.
    The 301-ulp case kills neither mutant; it pins the boundary from above.
    """
    C = remncomm(H3, np.eye(3), np.array(EvalB))
    _assert_equal_to_roundoff(C, expected)


# --------------------------------------------------------------------------
# The rotation into and out of the eigenbasis
# --------------------------------------------------------------------------


def test_a_nontrivial_eigenbasis_gives_the_projector_sum():
    """B has a planted two-fold degeneracy at a negative eigenvalue, in a random unitary basis.

    The reference is sum_k P_k A P_k over the planted eigenspaces {-1, -1},
    {2} and {3}, built from U rather than from eigh's output. Catches: the
    rotation applied in the wrong order, `.T` without `.conj()`, and `.conj()`
    without `.T` -- none of which any `EvecB = eye` case can see.
    """
    U, B, w, V, A, _ = _planted_system()
    C = remncomm(A, V, w)
    _assert_equal_to_roundoff(C, _projector_sum(U, A, [[0, 1], [2], [3]]), 1e-13)
    _assert_equal_to_roundoff(C @ B - B @ C, np.zeros((4, 4)), 1e-13)


def test_the_result_does_not_depend_on_the_basis_inside_a_degenerate_block():
    """Rotating the degenerate columns by a unitary leaves the answer unchanged.

    Catches: a diag-only body, whose answer moves with the basis.
    """
    _, _, w, V, A, _ = _planted_system()
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta) * 1j], [-np.sin(theta) * 1j, np.cos(theta)]])
    V_rotated = V.copy()
    V_rotated[:, :2] = V[:, :2] @ R
    _assert_equal_to_roundoff(remncomm(A, V_rotated, w), remncomm(A, V, w), 1e-13)


def test_eigenvalues_travel_with_their_columns():
    """Permuting the columns of EvecB together with EvalB leaves the answer unchanged.

    Catches: sorting EvalB inside the function, which decouples each
    eigenvalue from its eigenvector.
    """
    _, _, w, V, A, _ = _planted_system()
    perm = [2, 0, 3, 1]
    _assert_equal_to_roundoff(remncomm(A, V[:, perm], w[perm]), remncomm(A, V, w), 1e-13)


# --------------------------------------------------------------------------
# `.*` is element-wise for every operand type
# --------------------------------------------------------------------------


@pytest.mark.parametrize('A', [H3, sps.csr_matrix(H3), sps.csc_matrix(H3)], ids=['dense', 'csr', 'csc'])
def test_numpy_matrix_eigenvectors_get_an_elementwise_mask(A):
    """eigh of a numpy.matrix returns a numpy.matrix of eigenvectors -- the example's second site.

    That site passes a sparse singlet state, so the sparse cases are its real
    input; the format `state()` returns was not measured, so both are run.
    Every case rotates to a numpy.matrix, which MATLAB would hold as full.
    Catches: `A * degen_mask`, which is a MATRIX product for numpy.matrix and
    was measured 8.3066 away from the right answer, with no error raised; and
    choosing the branch from the input A, which has no `.multiply` to call.
    """
    w, V = np.linalg.eigh(np.matrix(np.diag([1.0, 1.0, 2.0])))
    assert isinstance(V, np.matrix)
    C = remncomm(A, V, w)
    assert isinstance(C, np.ndarray)
    _assert_equal_to_roundoff(C, BLOCK3)


def test_sparse_a_with_dense_eigenvectors_is_dense():
    """The example passes a sparse singlet state; the rotated operator is dense.

    Catches: choosing the sparse branch from the input A rather than from the
    rotated one (`.multiply` does not exist on an ndarray).
    """
    C = remncomm(sps.csr_matrix(H3), np.eye(3), np.array([1.0, 1.0, 2.0]))
    assert isinstance(C, np.ndarray)
    _assert_equal_to_roundoff(C, BLOCK3)


def test_dense_a_with_sparse_eigenvectors_is_dense():
    """A sparse EvecB around a dense A also rotates to a dense operator.

    Catches: choosing the sparse branch from EvecB.
    """
    C = remncomm(H3, sps.csr_matrix(np.eye(3)), np.array([1.0, 1.0, 2.0]))
    assert isinstance(C, np.ndarray)
    _assert_equal_to_roundoff(C, BLOCK3)


def test_sparse_a_with_sparse_eigenvectors_stays_sparse():
    """MATLAB returns sparse only when both operands are sparse, and so does `remncomm`.

    Catches: `np.multiply` on a sparse matrix, which returns an object array.
    """
    C = remncomm(sps.csr_matrix(H3), sps.csr_matrix(np.eye(3)), np.array([1.0, 1.0, 2.0]))
    assert sps.issparse(C)
    _assert_equal_to_roundoff(C, BLOCK3)


# --------------------------------------------------------------------------
# Consistency enforcement
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('A', 'EvecB', 'EvalB'),
    [
        (H2, np.eye(2), np.array([1, 2])),
        (H2, np.eye(2), np.array([1.0 + 0j, 2.0 + 0j])),
        (H2, np.eye(2), np.array([[1.0], [2.0]])),
        (H2, np.eye(2), np.array([[1.0, 2.0]])),
        (H2, np.eye(2), np.matrix([[1.0], [2.0]])),
        (np.array([[5.0]]), np.eye(1), np.array(3.0)),
        (np.array([[5.0]]), np.eye(1), 3.0),
        (H2, np.eye(2), [1.0, 2.0]),
        (H2, np.eye(2), np.array([1.0, np.nan])),
        (H2, np.eye(2), np.array([1.0, np.inf])),
        (H2, np.eye(2), np.array([1.0, 2.0, 3.0])),
    ],
    ids=[
        'integer',
        'complex-storage',
        'n-by-1',
        '1-by-n',
        'numpy-matrix',
        '0-d',
        'python-float',
        'list',
        'nan',
        'inf',
        'count-mismatch',
    ],
)
def test_evalb_is_refused(A, EvecB, EvalB):
    """Every clause of the EvalB check, with upstream's message verbatim.

    Catches: a missing `isfloat` (integer), a value-based `isreal` (complex
    storage with zero imaginary parts), a missing finiteness check (NaN would
    fall through to the spread message), and any second accepted orientation.
    """
    with pytest.raises(ValueError, match=re.escape(EVALB_MSG)):
        remncomm(A, EvecB, EvalB)


def test_a_one_element_vector_is_accepted():
    """The (1,) spelling of a 1x1 column is legal; only the 0-d spelling is not."""
    _assert_equal_to_roundoff(remncomm(np.array([[5.0]]), np.eye(1), np.array([3.0])), np.array([[5.0]]))


def test_single_precision_eigenvalues_are_accepted():
    """`isfloat(single(1))` is true in MATLAB, and float32 is a numpy floating type.

    The pair is exactly degenerate, so this checks acceptance only. The
    single-precision tolerance is pinned by
    `test_single_precision_eigenvalues_get_a_single_precision_tolerance`.
    """
    C = remncomm(H2, np.eye(2), np.array([1.0, 1.0], dtype=np.float32))
    _assert_equal_to_roundoff(C, H2)


def test_an_overflowing_spread_is_refused_without_a_warning():
    """max-min of [-1e308, 1e308] overflows; `remncomm` says so as upstream does, and only once.

    Catches: a missing spread check (np.spacing(inf) is NaN, every comparison
    is False, and a zero matrix comes back silently), and a spread computed
    outside `np.errstate`, whose RuntimeWarning is promoted to an error here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match=re.escape(SPREAD_MSG)):
            remncomm(H2, np.eye(2), np.array([-1e308, 1e308]))


def test_a_non_square_eigenvector_array_is_refused():
    """Catches: the pre-F233 `EvB` spelling of the message."""
    with pytest.raises(ValueError, match=re.escape(EVECB_MSG)):
        remncomm(H2, np.ones((2, 3)), np.array([1.0, 2.0]))


def test_a_non_hermitian_a_is_refused():
    """The A clause is unchanged by F233, and still runs first."""
    with pytest.raises(ValueError, match=re.escape(A_MSG)):
        remncomm(np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2), np.array([1.0, 2.0]))


def test_the_two_argument_form_is_gone():
    """Catches: the pre-F233 signature, which would silently ignore the eigenvalues."""

    # Called through Any so that the arity is checked at run time, which is
    # where the .m checks it, rather than being rejected by mypy first
    two_arguments = cast(Any, remncomm)
    with pytest.raises(TypeError):
        two_arguments(H2, np.eye(2))


# --------------------------------------------------------------------------
# The A clause is ishermitian: exact, and run on a sparse A as it is stored
# --------------------------------------------------------------------------

# The storages the A clause accepts; a scipy sparse array is refused before the test
A_CONTAINERS = [np.array, sps.csc_matrix, sps.csr_matrix]


class _UndensifiableCSR(sps.csr_matrix):
    """A csr_matrix that fails the test if anything converts it to a dense array."""

    def toarray(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')

    def todense(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')


def _random_sparse_hermitian(rng: np.random.Generator, dim: int, stored_per_row: int) -> np.ndarray:
    """M + M' for a random sparse complex M, as a dense array: exactly Hermitian in floating point."""

    # A random sparse complex M with a few stored entries per row
    rows = np.repeat(np.arange(dim), stored_per_row)
    cols = rng.integers(0, dim, size=dim * stored_per_row)
    vals = rng.standard_normal(dim * stored_per_row) + 1j * rng.standard_normal(dim * stored_per_row)
    random_matrix = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim)).toarray()

    return random_matrix + random_matrix.conj().T


def _with_one_ulp_of_asymmetry(hermitian: np.ndarray, perturbation: str) -> np.ndarray:
    """A copy of a Hermitian matrix whose conjugate symmetry is broken by the smallest possible step."""

    # Off-diagonal entries whose real and whose imaginary parts are nonzero
    perturbed = np.array(hermitian, dtype=complex)
    upper = np.triu(np.ones(perturbed.shape, dtype=bool), 1)
    row_re, col_re = np.argwhere(upper & (perturbed.real != 0))[0]
    row_im, col_im = np.argwhere(upper & (perturbed.imag != 0))[0]

    # One element moved one unit in the last place away from zero, or a real diagonal made complex by eps(0)
    if perturbation == 'off-diagonal-real-part':
        entry = perturbed[row_re, col_re]
        perturbed[row_re, col_re] = complex(np.nextafter(entry.real, np.copysign(np.inf, entry.real)), entry.imag)
    elif perturbation == 'off-diagonal-imaginary-part':
        entry = perturbed[col_im, row_im]
        perturbed[col_im, row_im] = complex(entry.real, np.nextafter(entry.imag, np.copysign(np.inf, entry.imag)))
    else:
        perturbed[0, 0] = complex(perturbed[0, 0].real, np.nextafter(0.0, 1.0))

    return perturbed


@pytest.mark.parametrize('container', A_CONTAINERS)
@pytest.mark.parametrize(
    'matrix',
    [
        pytest.param([[1, 1 + 2j], [1 - 2j, 2]], id='hermitian-complex'),
        pytest.param(
            [[np.inf, 0], [0, 1]],
            id='inf-on-diagonal',
            marks=pytest.mark.filterwarnings('ignore:invalid value encountered in matmul:RuntimeWarning'),
        ),
        pytest.param([[2, 0], [0, 3]], id='real-diagonal'),
    ],
)
def test_what_ishermitian_accepts_passes_the_a_clause(matrix, container):
    """MATLAB R2025b's remncomm returned a 2x2 matrix for each, with eye(2) and [1; 2].

    The rotation multiplies the infinite element by the identity's zeros, which gives NaN on
    both sides; numpy says so with a RuntimeWarning, which is silenced for that case alone.
    """

    C = remncomm(container(np.array(matrix, dtype=complex)), np.eye(2), np.array([1.0, 2.0]))

    assert C.shape == (2, 2)


@pytest.mark.parametrize('container', A_CONTAINERS)
@pytest.mark.parametrize(
    'matrix',
    [
        pytest.param([[1, 1 + 1e-12j], [1, 2]], id='imaginary-asymmetry-1e-12'),
        pytest.param([[1, 1 + 2j], [(1 - 2j) * (1 + 1e-12), 2]], id='relative-asymmetry-1e-12'),
        pytest.param([[1 + 1e-300j, 0], [0, 2]], id='complex-diagonal-1e-300'),
        pytest.param([[np.nan, 0], [0, 1]], id='nan-on-diagonal'),
        pytest.param(np.zeros((2, 3)), id='non-square'),
    ],
)
def test_what_ishermitian_refuses_is_refused_by_the_a_clause(matrix, container):
    """MATLAB R2025b's remncomm raised 'A must be a Hermitian matrix.' for each, dense and sparse.

    A tolerance-based comparison accepts the first three, which differ from their conjugate
    transpose by about one part in 1e12 or less.
    """

    with pytest.raises(ValueError, match=re.escape(A_MSG)):
        remncomm(container(np.array(matrix, dtype=complex)), np.eye(2), np.array([1.0, 2.0]))


@pytest.mark.parametrize('container', A_CONTAINERS)
@pytest.mark.parametrize('perturbation', ['off-diagonal-real-part', 'off-diagonal-imaginary-part', 'diagonal-eps0'])
@pytest.mark.parametrize('size', ['2x2', '300x300'])
def test_an_asymmetry_of_one_unit_in_the_last_place_is_refused(size, perturbation, container):
    """ishermitian tests A == A' exactly, so the smallest asymmetry a float64 can hold is refused.

    MATLAB R2025b's remncomm refused each perturbation of [2, 1+2i; 1-2i, 3], dense and sparse,
    and the real-part one of M + M' for a random sparse M of dimension 300, dense and sparse. The
    300-dimensional imaginary-part and diagonal cases were not run through remncomm.m; ishermitian,
    which its A clause calls, refused both on a sparse M + M' of dimension 300. The 300-dimensional
    matrix here is numpy's, built the same way.
    """

    # The Hermitian matrix MATLAB was given, or one built the same way
    if size == '2x2':
        hermitian = np.array([[2, 1 + 2j], [1 - 2j, 3]])
    else:
        hermitian = _random_sparse_hermitian(np.random.default_rng(20261028), 300, 6)
    dim = hermitian.shape[0]
    perturbed = container(_with_one_ulp_of_asymmetry(hermitian, perturbation))

    with pytest.raises(ValueError, match=re.escape(A_MSG)):
        remncomm(perturbed, np.eye(dim), np.arange(1.0, dim + 1.0))


@pytest.mark.parametrize('container', A_CONTAINERS)
def test_a_matrix_plus_its_conjugate_transpose_is_accepted(container):
    """M + M' is exactly Hermitian, so ishermitian accepts it: MATLAB R2025b's remncomm did, at dimension 300.

    With the identity eigenbasis and distinct eigenvalues, the part that commutes is the diagonal.
    """

    hermitian = _random_sparse_hermitian(np.random.default_rng(20261028), 300, 6)

    C = remncomm(container(hermitian), np.eye(300), np.arange(1.0, 301.0))

    _assert_equal_to_roundoff(C, np.diag(np.diag(hermitian)))


def test_the_a_clause_never_densifies_a_sparse_a():
    """ishermitian works on the stored entries, and so must `remncomm`, at any dimension.

    The EvecB clause runs right after the A clause, so its message shows that A passed.
    """

    hermitian = _UndensifiableCSR(sps.csr_matrix(H2))
    not_hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0], [0.0, -3.0]])))

    # The premise: the stand-in refuses to become dense
    with pytest.raises(AssertionError, match='converted to a dense array'):
        hermitian.toarray()

    with pytest.raises(ValueError, match=re.escape(EVECB_MSG)):
        remncomm(hermitian, np.ones((2, 3)), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match=re.escape(A_MSG)):
        remncomm(not_hermitian, np.ones((2, 3)), np.array([1.0, 2.0]))


@pytest.mark.parametrize(
    ('pair_broken', 'message'), [(False, EVECB_MSG), (True, A_MSG)], ids=['hermitian', 'one-pair-broken']
)
def test_a_sparse_a_too_big_to_densify_is_checked_as_it_is(pair_broken, message):
    """A sparse complex A whose dense copy cannot be allocated is tested on its stored entries.

    A has dimension 2**22, so a dense complex copy would take 2**48 bytes (256 TiB), with a few
    thousand stored entries that reach its last row and column. The check must reach its verdict
    allocating no more than a few copies of A's own arrays: at most 64 bytes for each column and
    each stored entry. A non-square EvecB stops the call right after the A clause, with the EvecB
    message when A passed and the A message when one conjugate pair is broken.
    """

    # A real diagonal every 1024 columns and Hermitian pairs mirrored across the antidiagonal
    dim = 2**22
    diagonal_positions = np.arange(0, dim, 1024)
    pair_rows = np.arange(0, dim // 2, 4096)
    pair_cols = dim - 1 - pair_rows
    pair_values = (pair_rows + 1) * (1 + 2j)
    mirrored_values = pair_values.conj()
    if pair_broken:
        mirrored_values[-1] = pair_values[-1]
    rows = np.concatenate([diagonal_positions, pair_rows, pair_cols])
    cols = np.concatenate([diagonal_positions, pair_cols, pair_rows])
    vals = np.concatenate([diagonal_positions + 1.0 + 0j, pair_values, mirrored_values])
    A = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim))

    # Trace what the call allocates above what is already held
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        held_before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        with pytest.raises(ValueError, match=re.escape(message)):
            remncomm(A, np.ones((2, 3)), np.array([1.0, 2.0]))
        call_peak = tracemalloc.get_traced_memory()[1] - held_before
    finally:
        if not already_tracing:
            tracemalloc.stop()

    assert call_peak < 64 * (dim + A.nnz)


# --------------------------------------------------------------------------
# The A clause is the definition of ishermitian, and nothing is made dense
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


def _ishermitian_by_definition(matrix: np.ndarray) -> bool:
    """MATLAB's ishermitian(A) from its definition, A == A', compared one element at a time.

    The elements are compared as Python complex numbers, so the reference shares no code with
    `remncomm`. NaN is unequal to itself, as in MATLAB, and a matrix that is not square is not Hermitian.
    """

    dense = np.asarray(matrix, dtype=complex)
    if dense.shape[0] != dense.shape[1]:
        return False

    return all(
        complex(dense[row, col]) == complex(dense[col, row]).conjugate()
        for row in range(dense.shape[0])
        for col in range(dense.shape[0])
    )


def _hermitian_matrices_and_their_smallest_perturbations() -> list[np.ndarray]:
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


def _a_clause_accepts(A: Any) -> bool:
    """Whether remncomm's A clause accepts A: a non-square EvecB then stops the call with its own message."""

    dim = A.shape[0]
    with pytest.raises(ValueError) as refusal:
        remncomm(A, np.ones((dim, dim + 1)), np.arange(1.0, dim + 1.0))
    message = str(refusal.value)
    assert message in (A_MSG, EVECB_MSG), message

    return message == EVECB_MSG


@pytest.fixture
def dense_conversions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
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


@pytest.mark.parametrize('container', [np.array, sps.csr_matrix, sps.csc_matrix, sps.coo_matrix])
def test_each_a_clause_verdict_is_the_definition_of_ishermitian_element_by_element(container):
    """The A clause accepts A exactly when A == A' holds for every element.

    The reference is the definition itself, not a verdict recorded from `remncomm`. Catches: a
    tolerance such as np.allclose's, which accepts all 76 smallest perturbations; A.T in place of
    A', which accepts the complex symmetric matrices and the complex diagonals; and NaN taken to
    be equal to itself.
    """

    family = _hermitian_matrices_and_their_smallest_perturbations()

    # The premise: the family holds many matrices that a tolerance accepts and the definition refuses
    tolerated = [
        matrix for matrix in family if matrix.shape[0] == matrix.shape[1] and np.allclose(matrix, matrix.conj().T)
    ]
    assert sum(not _ishermitian_by_definition(matrix) for matrix in tolerated) >= 76

    # remncomm's verdict on each matrix, set against the definition's
    disagreements: list[tuple[int, bool]] = []
    for index, matrix in enumerate(family):
        accepted = _a_clause_accepts(container(matrix))
        if accepted != _ishermitian_by_definition(matrix):
            disagreements.append((index, accepted))

    assert disagreements == []


@pytest.mark.parametrize('container', [sps.csr_matrix, sps.csc_matrix, sps.coo_matrix])
def test_the_a_clause_converts_no_sparse_matrix_to_dense(dense_conversions, container):
    """No toarray or todense is called on any sparse matrix while A is checked.

    The record covers every public sparse class, so it sees a conversion of A and of any
    transpose or comparison made on the way. Catches: a dense copy of A, a dense copy of the
    conjugate transpose alone, and a dense copy compared exactly, whose
    verdicts are all right.
    """

    hermitian = container(np.array([[1.0, 2.0 - 1.0j, 0.0], [2.0 + 1.0j, -3.0, 0.5j], [0.0, -0.5j, 4.0]]))
    not_hermitian = container(np.array([[1.0, 2.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 4.0]]))

    # The premise: a conversion of this storage is recorded
    hermitian.toarray()
    assert f'{type(hermitian).__name__}.toarray' in dense_conversions
    dense_conversions.clear()

    # One A accepted and one refused, with nothing converted
    assert _a_clause_accepts(hermitian)
    assert not _a_clause_accepts(not_hermitian)

    assert dense_conversions == []


@pytest.mark.parametrize('container', [sps.csr_matrix, sps.csc_matrix])
def test_a_sparse_hermitian_a_in_a_nontrivial_eigenbasis_gives_the_projector_sum(container):
    """The example hands remncomm a sparse state, and a sparse, exactly Hermitian A keeps its answer.

    (A0 + A0')/2 is exactly Hermitian, so an exact check and a tolerant one both accept it and
    give the same value. The reference is the projector sum over the planted eigenspaces, built
    from U and not through `remncomm`.
    """

    U, _, w, V, A, _ = _planted_system()
    assert _ishermitian_by_definition(A)

    C = remncomm(container(A), V, w)

    _assert_equal_to_roundoff(C, _projector_sum(U, A, [[0, 1], [2], [3]]), 1e-13)


# --------------------------------------------------------------------------
# Recorded divergences, pinned so that a change to either is deliberate
# --------------------------------------------------------------------------


def test_empty_input_raises_where_matlab_returns_empty():
    """MATLAB R2026a returns a 0x0 double here (measured); numpy refuses max() of an empty array.

    The error is numpy's own, raised from the spread's `np.max`, and the match
    pins that path: a refusal with the EvalB message would not satisfy it. See
    `DIV: b4eb0b9ec32583ea06b155`.
    """
    with pytest.raises(ValueError, match='zero-size array to reduction operation maximum'):
        remncomm(np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0))


def test_a_spread_of_exactly_realmax_merges_everything_and_says_so():
    """np.spacing(realmax) is inf where MATLAB's eps(realmax) is 2^971 (both measured).

    MATLAB therefore keeps only the diagonal here and `remncomm` keeps all of
    H2. numpy announces the overflow, so the divergence is not silent. See
    `DIV: 1a1fe04af990ed90aa5bc8`.
    """
    with pytest.warns(RuntimeWarning, match='overflow encountered in spacing'):
        C = remncomm(H2, np.eye(2), np.array([0.0, np.finfo(float).max]))
    _assert_equal_to_roundoff(C, H2)
