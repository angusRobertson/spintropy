"""Contract tests for src/spintropy/kernel/utilities/hdot.py.

The body of `hdot.m` is a single line:

    H=sum(conj(A).*B,'all');

`.*` is element-wise in MATLAB for every numeric type, unconditionally. In
Python `*` is element-wise for `ndarray` but is MATRIX MULTIPLICATION for
`numpy.matrix`, so the obvious transliteration `np.sum(np.conj(a) * b)`
returns `sum(A^H @ B)` instead of `trace(A^H B)` whenever either operand is
a `numpy.matrix` -- a different number, silently, with no shape change and no
error. `numpy.matrix` reaches `hdot` because a scipy sparse matrix added to a
dense ndarray yields a `numpy.matrix`.

`test_matrix_operands_match_ndarray` is the regression guard for that. With
the line `h = np.sum(np.conj(a) * b)` in place of the body, five tests fail:
that test at shapes (2,2), (4,4) and (7,7), plus
`test_theme_bbbbb_sparse_plus_dense_makes_a_matrix` and
`test_output_is_a_scalar[matrix]`. Two tests that look like
guards deliberately are not: `test_the_star_operator_is_the_trap` asserts on
numpy's own semantics rather than on `hdot`, so it passes either way and is
documentation, not a guard; and the (1,1) shape passes too, because a 1x1
matrix product and a 1x1 element-wise product are the same number.

Ground truth is `trace(A^H B)`, which `hdot` exists to compute in O(n^2)
rather than O(n^3), plus one closed-form 2x2 case worked out by hand so that
the suite is not merely numpy checked against numpy.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy
import scipy.sparse as sps

from _device_standin import DeviceArray, DeviceSparse, install_cupy_backend, install_device_backend
from spintropy import hdot

# numpy.matrix is deprecated and constructing one warns, but the type still arrives at hdot from
# scipy sparse arithmetic, so the tests build it deliberately and silence the warning here only
pytestmark = pytest.mark.filterwarnings('ignore::PendingDeprecationWarning')

# Values are O(1) here by construction, so one absolute floor serves beside
# the relative tolerance and neither is the numpy.testing default.
RTOL = 1e-13
ATOL = 1e-13


def _pair(shape, seed, real=False):
    """A reproducible operand pair of the given shape."""
    rng = np.random.default_rng(seed)
    if real:
        return rng.standard_normal(shape), rng.standard_normal(shape)
    a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    b = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return a, b


def _dense(x):
    """Densify an operand of any of the three types under test."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _truth(a, b):
    """trace(A^H B), the O(n^3) definition hdot is a fast route to."""
    return np.trace(_dense(a).conj().T @ _dense(b))


# --------------------------------------------------------------------------
# The identity hdot exists to exploit
# --------------------------------------------------------------------------


def test_closed_form_2x2():
    """A hand-computed case, so the suite does not only check numpy vs numpy.

    A = [[1+2j, 3 ], B = [[1, 1j],
         [0,    1j]]      [2, 4 ]]

    sum(conj(A).*B) = (1-2j)*1 + 3*1j + 0*2 + (-1j)*4 = 1 - 3j
    """
    a = np.array([[1 + 2j, 3 + 0j], [0 + 0j, 0 + 1j]])
    b = np.array([[1 + 0j, 0 + 1j], [2 + 0j, 4 + 0j]])

    np.testing.assert_allclose(hdot(a, b), 1 - 3j, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(_truth(a, b), 1 - 3j, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('shape', [(1, 1), (2, 2), (4, 4), (7, 7), (3, 5)])
def test_ndarray_equals_trace_of_a_herm_b(shape):
    """hdot(A,B) == trace(A^H B) for dense complex operands, square or not."""
    a, b = _pair(shape, seed=34_001)
    np.testing.assert_allclose(hdot(a, b), _truth(a, b), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('shape', [(1, 1), (4, 4), (3, 5)])
def test_real_operands(shape):
    """Real operands: conj is a no-op, so the answer is trace(A^T B)."""
    a, b = _pair(shape, seed=34_002, real=True)
    result = hdot(a, b)
    np.testing.assert_allclose(result, np.trace(a.T @ b), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(result, np.sum(a * b), rtol=RTOL, atol=ATOL)
    assert np.isreal(result)


def test_conjugation_is_on_the_first_argument():
    """hdot is sesquilinear in A, not B: hdot(A,B) == conj(hdot(B,A)).

    A test that dropped the conj entirely would still pass the trace check
    against a wrongly-conjugated truth, so pin the asymmetry directly.
    """
    a, b = _pair((4, 4), seed=34_003)
    np.testing.assert_allclose(hdot(a, b), np.conj(hdot(b, a)), rtol=RTOL, atol=ATOL)
    # And it is genuinely conjugated -- not a symmetric sum(A*B).
    assert not np.isclose(hdot(a, b), np.sum(a * b), rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------
# A regression guard: numpy.matrix must not take the matmul path
# --------------------------------------------------------------------------


@pytest.mark.parametrize('shape', [(1, 1), (2, 2), (4, 4), (7, 7)])
def test_matrix_operands_match_ndarray(shape):
    """numpy.matrix operands must give the ndarray answer.

    This is the regression guard. With `np.sum(np.conj(a) * b)` as the body,
    numpy.matrix's `__mul__` is matrix multiplication, so hdot would return
    sum(A^H @ B) and this assertion fails by an O(1) margin at shapes (2,2),
    (4,4) and (7,7). np.multiply is element-wise for every input type.

    The (1,1) case is carried as a boundary, not as a guard: it passes with
    that body too, because for a 1x1 operand the matrix product and the
    element-wise product coincide.
    """
    a, b = _pair(shape, seed=34_004)
    expected = _truth(a, b)

    np.testing.assert_allclose(hdot(a, b), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(np.matrix(a), np.matrix(b)), expected, rtol=RTOL, atol=ATOL)
    # Mixed operands travel the same dense branch and must agree too.
    np.testing.assert_allclose(hdot(np.matrix(a), b), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(a, np.matrix(b)), expected, rtol=RTOL, atol=ATOL)


def test_the_star_operator_is_the_trap():
    """Document the numpy behaviour that makes the transliteration's error silent.

    For ndarray, `*` and np.multiply agree, which is exactly why casual testing
    misses the error. For numpy.matrix they do not, and only np.multiply is the
    faithful rendering of MATLAB's `.*`.
    """
    a, b = _pair((4, 4), seed=34_005)
    expected = _truth(a, b)

    # ndarray: the two spellings are indistinguishable.
    np.testing.assert_allclose(np.sum(np.conj(a) * b), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.sum(np.multiply(np.conj(a), b)), expected, rtol=RTOL, atol=ATOL)

    # numpy.matrix: `*` is matmul and is wrong; np.multiply is right.
    am, bm = np.matrix(a), np.matrix(b)
    np.testing.assert_allclose(np.sum(np.multiply(np.conj(am), bm)), expected, rtol=RTOL, atol=ATOL)
    assert not np.isclose(np.sum(np.conj(am) * bm), expected, rtol=1e-6, atol=1e-6)


def test_theme_bbbbb_sparse_plus_dense_makes_a_matrix():
    """The provenance of the numpy.matrix, pinned so the premise cannot rot.

    This is the arithmetic that experiments/fieldscan_magn.py performs on Hc,
    and the reason hdot was ever handed a numpy.matrix
    (giant_spin/quartet_magn.py).
    """
    a, b = _pair((4, 4), seed=34_006)
    contaminated = sps.csc_matrix(a) + b

    assert isinstance(contaminated, np.matrix)
    assert not sps.issparse(contaminated)

    # hdot must be correct on it regardless.
    np.testing.assert_allclose(hdot(contaminated, b), _truth(np.asarray(contaminated), b), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# The sparse branch
# --------------------------------------------------------------------------


@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo', 'lil'])
def test_sparse_sparse(fmt):
    """Both operands sparse: read at the stored entries, never densified."""
    a, b = _pair((6, 6), seed=34_007)
    a[np.abs(a) < 0.8] = 0
    b[np.abs(b) < 0.8] = 0
    a_sp = sps.csr_matrix(a).asformat(fmt)
    b_sp = sps.csr_matrix(b).asformat(fmt)

    np.testing.assert_allclose(hdot(a_sp, b_sp), _truth(a, b), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(a_sp, b_sp), hdot(a, b), rtol=RTOL, atol=ATOL)


def test_sparse_dense():
    """Sparse first argument with a dense second: the dense one is read at the sparse one's entries."""
    a, b = _pair((6, 6), seed=34_008)
    a[np.abs(a) < 0.8] = 0
    np.testing.assert_allclose(hdot(sps.csr_matrix(a), b), _truth(a, b), rtol=RTOL, atol=ATOL)


def test_sparse_real():
    """Real sparse operands stay real."""
    rng = np.random.default_rng(34_009)
    a = rng.standard_normal((5, 5))
    b = rng.standard_normal((5, 5))
    a[np.abs(a) < 0.8] = 0
    result = hdot(sps.csr_matrix(a), sps.csr_matrix(b))
    np.testing.assert_allclose(result, np.trace(a.T @ b), rtol=RTOL, atol=ATOL)


def test_np_multiply_is_not_a_valid_repair_for_the_sparse_branch():
    """Why the sparse branch exists and must not be collapsed into np.multiply.

    np.multiply handles spmatrix-vs-spmatrix, but against a dense operand it
    returns an object-dtype ndarray in which every element is the whole
    sparse matrix -- silently. Summing that gives a sparse matrix, not a
    scalar, and nothing downstream of hdot rejects it.

    Pinned so that anyone tempted to unify the two branches trips over it.
    """
    a = np.arange(4, dtype=float).reshape(2, 2) + 1
    b = np.arange(4, dtype=float).reshape(2, 2) + 5
    a_sp = sps.csc_matrix(a)

    # Sparse-vs-sparse is fine.
    assert sps.issparse(np.multiply(a_sp, sps.csc_matrix(b)))

    # Sparse-vs-dense is the trap.
    trap = np.multiply(a_sp, b)
    assert isinstance(trap, np.ndarray)
    assert trap.dtype == object
    # The sum is a matrix, where a scalar was wanted
    assert sps.issparse(np.sum(trap))

    # The branch that is actually taken gets it right.
    np.testing.assert_allclose(hdot(a_sp, b), np.sum(a * b), rtol=RTOL, atol=ATOL)


def test_dense_sparse_operands_agree_with_dense():
    """hdot.m's `conj(A).*B` has no sparsity asymmetry, so neither may hdot.

    With a dense `a` and a sparse `b`, a selector `sps.issparse(a) or
    sps.issparse(b)` followed by `a.conj().multiply(b)` fails, because an
    ndarray has no `multiply`. `hdot` must accept a dense first operand and a
    sparse second one, whoever calls it. `grape_hilb.py` densifies both
    states on entry (`DIV: 8c1a4f0b57e29d3641bc7a`), so its overlaps see two
    dense operands.
    """
    a, b = _pair((4, 4), seed=34_010)
    np.testing.assert_allclose(hdot(a, sps.csr_matrix(b)), np.trace(a.conj().T @ b), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('shape', [(1, 1), (2, 2), (4, 4), (7, 7), (3, 5)])
def test_all_four_sparsity_combinations_agree(shape):
    """hdot.m's one line: every sparsity combination must give the same number."""
    a, b = _pair(shape, seed=38_011)
    reference = np.sum(np.multiply(np.conj(a), b))
    np.testing.assert_allclose(hdot(a, b), reference, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(sps.csr_matrix(a), b), reference, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(a, sps.csr_matrix(b)), reference, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(sps.csr_matrix(a), sps.csr_matrix(b)), reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# The sparse branch reads stored entries and builds no matrix
# --------------------------------------------------------------------------

# Every two-dimensional scipy sparse class, as a matrix and as an array
SPARSE_CLASSES = tuple(
    getattr(sps, f'{fmt}_{kind}')
    for fmt in ('bsr', 'coo', 'csc', 'csr', 'dia', 'dok', 'lil')
    for kind in ('matrix', 'array')
)


def _counting_init(original_init, class_name, built):
    """A stand-in for a sparse class's __init__ that records each matrix made."""

    def counting_init(self, *args, **kwargs):
        built.append(class_name)
        original_init(self, *args, **kwargs)

    return counting_init


def _count_sparse_constructions(monkeypatch):
    """Make every scipy sparse class record its constructions in the list returned."""
    built: list[str] = []
    for sparse_class in SPARSE_CLASSES:
        monkeypatch.setattr(
            sparse_class, '__init__', _counting_init(sparse_class.__init__, sparse_class.__name__, built)
        )
    return built


def _pre_fix(a, b):
    """scipy's element-wise product, then its sum: a reference for the stored-entry read."""
    if sps.issparse(a):
        return a.conj().multiply(b).sum()
    return b.multiply(np.conj(a)).sum()


def _dense_any(x):
    """Densify an operand of any dimension, a sparse one's duplicates summed."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _numpy_matrix(x):
    """A numpy.matrix made at collection time, where the module's warning filter does not yet apply."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PendingDeprecationWarning)
        return np.matrix(x)


def _coil_and_state(fmt, seed, shape=(9, 9), stored_count=12):
    """A sparse operand with few stored entries, as a detection coil is, and a dense complex state."""
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(stored_count) + 1j * rng.standard_normal(stored_count)
    rows = rng.integers(0, shape[0], stored_count)
    cols = rng.integers(0, shape[1], stored_count)
    coil = sps.coo_matrix((values, (rows, cols)), shape=shape).asformat(fmt)
    state = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return coil, state


def _non_canonical(fmt):
    """A 4 x 5 complex operand stored with a duplicate entry, unsorted indices and an explicit zero.

    In every format the entry at row 0 is stored twice (1+2j and 2-1j), the
    indices of a row or column run out of order, and one entry holds an
    explicit 0j.
    """
    data = np.array([1 + 2j, 3 - 1j, 2 - 1j, 0j, 0.5 + 0.5j, 4j])
    if fmt == 'csr':
        indptr = np.array([0, 3, 3, 5, 6])
        operand = sps.csr_matrix((data, np.array([3, 1, 3, 4, 0, 2]), indptr), shape=(4, 5))
    elif fmt == 'csc':
        indptr = np.array([0, 3, 3, 5, 6, 6])
        operand = sps.csc_matrix((data, np.array([3, 1, 3, 2, 0, 1]), indptr), shape=(4, 5))
    else:
        rows = np.array([0, 0, 0, 2, 2, 3])
        operand = sps.coo_matrix((data, (rows, np.array([3, 1, 3, 4, 0, 2]))), shape=(4, 5))
    assert not operand.has_canonical_format
    return operand


def _sparse_cases():
    """Operand pairs that reach the sparse branch, each as a pytest param with an id."""
    cases = []

    # Each format of the sparse operand against a dense state and a fuller sparse one, both ways round
    for fmt in ('csr', 'csc', 'coo', 'lil', 'dok', 'bsr', 'dia'):
        coil, state = _coil_and_state('csr', seed=62_100)
        coil = coil.asformat(fmt)
        fuller = sps.csr_matrix(np.where(np.abs(state) > 0.7, state, 0))
        cases.append(pytest.param(coil, state, id=f'{fmt}-dense'))
        cases.append(pytest.param(state, coil, id=f'dense-{fmt}'))
        cases.append(pytest.param(coil, fuller, id=f'{fmt}-sparser-first'))
        cases.append(pytest.param(fuller, coil, id=f'{fmt}-sparser-second'))
        cases.append(pytest.param(coil, fuller.asformat('csc'), id=f'{fmt}-csc'))

    # Real operands, and a numpy.matrix state
    coil, state = _coil_and_state('csc', seed=62_101)
    cases.append(pytest.param(sps.csc_matrix(coil.real), state.real, id='real-csc-dense'))
    cases.append(pytest.param(state.real, sps.csr_matrix(coil.real), id='real-dense-csr'))
    cases.append(pytest.param(coil, _numpy_matrix(state), id='csc-numpy-matrix'))
    cases.append(pytest.param(_numpy_matrix(state), coil, id='numpy-matrix-csc'))

    # Rectangular, column, row and single-element shapes
    for shape, stored_count in (((3, 5), 6), ((7, 1), 4), ((1, 7), 4), ((1, 1), 1)):
        coil, state = _coil_and_state('csc', seed=62_102, shape=shape, stored_count=stored_count)
        label = f'{shape[0]}x{shape[1]}'
        cases.append(pytest.param(coil, state, id=f'csc-dense-{label}'))
        cases.append(pytest.param(state, coil.tocsr(), id=f'dense-csr-{label}'))
        cases.append(pytest.param(coil, sps.csr_matrix(state), id=f'csc-csr-{label}'))

    # Duplicate entries, unsorted indices and explicit zeros, on either side
    state = np.random.default_rng(62_103).standard_normal((4, 5)) + 1j
    for fmt in ('csr', 'csc', 'coo'):
        cases.append(pytest.param(_non_canonical(fmt), state, id=f'non-canonical-{fmt}-dense'))
        cases.append(pytest.param(state, _non_canonical(fmt), id=f'dense-non-canonical-{fmt}'))
        cases.append(pytest.param(_non_canonical(fmt), sps.csr_matrix(state), id=f'non-canonical-{fmt}-csr'))
        cases.append(pytest.param(sps.csc_matrix(state), _non_canonical(fmt), id=f'csc-non-canonical-{fmt}'))
    cases.append(pytest.param(_non_canonical('csr'), _non_canonical('csc'), id='non-canonical-both'))

    # No stored entries at all
    empty = sps.csr_matrix((4, 5), dtype=complex)
    cases.append(pytest.param(empty, state, id='empty-dense'))
    cases.append(pytest.param(state, empty.tocsc(), id='dense-empty'))
    cases.append(pytest.param(empty, sps.csr_matrix(state), id='empty-csr'))
    cases.append(pytest.param(sps.csc_matrix(state), empty, id='csc-empty'))

    # The sparse array interface
    coil, state = _coil_and_state('csr', seed=62_104)
    cases.append(pytest.param(sps.csr_array(coil), state, id='csr-array-dense'))
    cases.append(pytest.param(state, sps.csc_array(coil), id='dense-csc-array'))
    fuller = sps.coo_array(np.where(np.abs(state) > 0.7, state, 0))
    cases.append(pytest.param(sps.csr_array(coil), fuller, id='csr-array-coo-array'))
    return cases


@pytest.mark.parametrize(('a', 'b'), _sparse_cases())
def test_sparse_branch_equals_the_element_wise_product(a, b):
    """The stored-entry read gives what scipy's element-wise product and sum gave, to rounding.

    Each case is checked against the sparse branch as it stood before
    (`a.conj().multiply(b).sum()`, or `b.multiply(np.conj(a)).sum()` for a
    dense `a`) and against sum(conj(A).*B) on the operands made dense, over
    every scipy format, real and complex values, a numpy.matrix state,
    rectangular, column, row and 1 x 1 shapes, duplicate entries, unsorted
    indices, explicit zeros, no stored entries, and the sparse array
    interface.
    """
    dense_truth = np.sum(np.conj(_dense_any(a)) * _dense_any(b))
    result = hdot(a, b)
    np.testing.assert_allclose(result, _pre_fix(a, b), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(result, dense_truth, rtol=RTOL, atol=ATOL)
    assert np.ndim(result) == 0


@pytest.mark.skipif(
    tuple(int(part) for part in scipy.__version__.split('.')[:2]) < (1, 14),
    reason='scipy before 1.14 has no one-dimensional sparse arrays',
)
def test_one_dimensional_sparse_arrays():
    """A one-dimensional sparse array keeps scipy's element-wise product, and gives sum(conj(A).*B)."""
    rng = np.random.default_rng(62_108)
    first = rng.standard_normal(7) + 1j * rng.standard_normal(7)
    second = rng.standard_normal(7) + 1j * rng.standard_normal(7)
    first[[1, 4]] = 0
    expected = np.vdot(first, second)
    np.testing.assert_allclose(hdot(sps.csr_array(first), second), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(second, sps.coo_array(first)), np.conj(expected), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(sps.dok_array(first), sps.csr_array(second)), expected, rtol=RTOL, atol=ATOL)


def test_conjugation_stays_on_a_when_b_is_the_sparser():
    """With both operands sparse the entries are read from the sparser, b here, and A is still the conjugated one."""
    coil, state = _coil_and_state('csc', seed=62_105)
    fuller = sps.csr_matrix(np.where(np.abs(state) > 0.5, state, 0))
    assert coil.nnz < fuller.nnz
    expected = np.sum(np.conj(fuller.toarray()) * coil.toarray())
    np.testing.assert_allclose(hdot(fuller, coil), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(hdot(coil, fuller), np.conj(expected), rtol=RTOL, atol=ATOL)
    assert not np.isclose(hdot(fuller, coil), np.sum(fuller.toarray() * coil.toarray()), rtol=1e-6, atol=1e-6)


def test_the_construction_counter_sees_the_pre_fix_branch(monkeypatch):
    """The counter below is live: a branch's conjugate copy and product each register."""
    coil, state = _coil_and_state('csc', seed=62_106)
    built = _count_sparse_constructions(monkeypatch)
    _pre_fix(coil, state)
    assert 'csc_matrix' in built
    assert 'coo_matrix' in built


@pytest.mark.parametrize('sparse_first', [True, False], ids=['sparse-first', 'sparse-second'])
@pytest.mark.parametrize('other_kind', ['ndarray', 'numpy-matrix', 'csr', 'csc'])
@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
def test_the_sparse_branch_builds_no_sparse_matrix(monkeypatch, fmt, other_kind, sparse_first):
    """A coil-sized sparse operand is read in place: no conjugate copy, no product, no conversion.

    A branch that builds a conjugate copy and a COO product on every call
    costs 115 us a call for a 9 x 9 CSC coil with 12 stored entries against
    a dense state, where the stored-entry read takes 8.5 us (scipy 1.16.1),
    in an observable loop that calls it once a time step. Every scipy sparse
    class counts its constructions here, and none may happen. The sparse
    operand is the sparser of two sparse ones, so it is the one read.
    """
    coil, state = _coil_and_state(fmt, seed=62_107)
    if other_kind == 'numpy-matrix':
        other = np.matrix(state)
    elif other_kind in ('csr', 'csc'):
        other = sps.csr_matrix(np.where(np.abs(state) > 0.5, state, 0)).asformat(other_kind)
        assert coil.nnz < other.nnz
    else:
        other = state
    a, b = (coil, other) if sparse_first else (other, coil)
    expected = np.sum(np.conj(_dense_any(a)) * _dense_any(b))

    built = _count_sparse_constructions(monkeypatch)
    result = hdot(a, b)

    assert built == []
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


def _hand_operands():
    """A 3 x 3 sparse A and a B whose sum(conj(A).*B,'all') is worked out by hand.

    A stores (0,0) twice, 1+2j and 1j, which sum to 1+3j; (2,1) holds 3; (1,2)
    holds an explicit zero. B is 9 wherever A stores nothing. By hand,
    conj(1+3j)*2 + conj(3)*(-1j) + 0*(5j) = 2-6j - 3j = 2-9j.
    """
    a = sps.csc_matrix((np.array([1 + 2j, 1j, 3, 0j]), (np.array([0, 0, 2, 1]), np.array([0, 0, 1, 2]))), shape=(3, 3))
    b = np.array([[2, 9, 9], [9, 9, 5j], [9, -1j, 9]])
    return a, b


@pytest.mark.parametrize('fmt', ['csc', 'csr', 'coo', 'lil'])
def test_a_hand_worked_value_in_every_order(fmt):
    """sum(conj(A).*B,'all') = 2-9j, worked by hand; swapping the operands conjugates it.

    B is given dense, as a full sparse matrix, and as a sparse matrix whose
    (2,1) entry is stored as two duplicates, -0.5j and -0.5j, which must sum.
    """
    a, b = _hand_operands()
    a = a.asformat(fmt) if fmt != 'csc' else a
    b_duplicated = sps.csr_matrix(
        (np.array([2, 5j, -0.5j, -0.5j]), (np.array([0, 1, 2, 2]), np.array([0, 2, 1, 1]))), shape=(3, 3)
    )
    for b_form in (b, sps.csr_matrix(b), sps.csc_matrix(b), b_duplicated):
        assert hdot(a, b_form) == pytest.approx(2 - 9j, abs=1e-14)
        assert hdot(b_form, a) == pytest.approx(2 + 9j, abs=1e-14)


# The sparse methods that make a new matrix or a dense copy, which the sparse branch must not call
FORBIDDEN_METHODS = (
    'conj',
    'conjugate',
    'multiply',
    'tocoo',
    'tocsr',
    'tocsc',
    'toarray',
    'todense',
    'copy',
    'astype',
    'sum',
    'asformat',
)


def _forbid_matrix_making_methods(monkeypatch, sparse_classes):
    """Make each named method of each sparse class raise, so that a call to it fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError('the sparse branch called a method that makes a matrix')

    for sparse_class in sparse_classes:
        for method_name in FORBIDDEN_METHODS:
            monkeypatch.setattr(sparse_class, method_name, refuse)


@pytest.mark.parametrize('other_kind', ['ndarray', 'csr', 'csc'])
@pytest.mark.parametrize('fmt', ['csr', 'csc'])
def test_no_copy_conversion_or_densification_of_either_sparse_operand(monkeypatch, fmt, other_kind):
    """A CSR or CSC coil is read where it lies, and a CSR or CSC partner is indexed, never densified.

    The hand-worked case of `test_a_hand_worked_value_in_every_order`, with
    every scipy method that conjugates, multiplies, converts, copies, sums or
    densifies a CSR or CSC operand made to raise. This holds apart from the
    construction counter above: `toarray()` on the partner builds no sparse
    matrix, and is refused here.
    """
    a, b = _hand_operands()
    a = a.asformat(fmt)
    other = b if other_kind == 'ndarray' else sps.csr_matrix(b).asformat(other_kind)
    _forbid_matrix_making_methods(monkeypatch, (sps.csr_matrix, sps.csc_matrix))
    assert hdot(a, other) == pytest.approx(2 - 9j, abs=1e-14)
    assert hdot(other, a) == pytest.approx(2 + 9j, abs=1e-14)


# --------------------------------------------------------------------------
# The grumble, verbatim error strings
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('shape_a', 'shape_b'),
    [((4, 4), (4, 5)), ((4, 4), (5, 4)), ((3, 5), (5, 3)), ((2, 2), (4, 4))],
)
def test_shape_mismatch_grumbles(shape_a, shape_b):
    """hdot.m's grumble: 'the two inputs must have identical dimensions.'"""
    a = np.zeros(shape_a, dtype=complex)
    b = np.zeros(shape_b, dtype=complex)
    with pytest.raises(ValueError, match='identical dimensions'):
        hdot(a, b)


@pytest.mark.parametrize('bad', ['not a matrix', None, [[1, 2], [3, 4]], {'a': 1}])
def test_non_numeric_grumbles(bad):
    """hdot.m's grumble: 'both inputs must be numeric.', either argument."""
    good = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='both inputs must be numeric'):
        hdot(bad, good)
    with pytest.raises(ValueError, match='both inputs must be numeric'):
        hdot(good, bad)


def test_grumble_fires_by_default():
    """The shape check must reach production, not just the fixture.

    No gate switches the grumble off, so the MATLAB message is what a caller
    sees, and a test asserting on _grumble cannot pass vacuously for want of
    a fixture.
    """
    a = np.zeros((4, 4), dtype=complex)
    b = np.zeros((4, 5), dtype=complex)
    with pytest.raises(ValueError, match='identical dimensions'):
        hdot(a, b)


# --------------------------------------------------------------------------
# The output contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize('kind', ['ndarray', 'matrix', 'sparse'])
def test_output_is_a_scalar(kind):
    """Every branch must return a bare scalar, not a 1x1 matrix.

    Written against _gripe's check_scalar, which has since been removed. The
    assertions below are what that check was standing in for, so they are
    stated here directly instead.
    """
    a, b = _pair((4, 4), seed=34_011)
    if kind == 'matrix':
        a, b = np.matrix(a), np.matrix(b)
    elif kind == 'sparse':
        a, b = sps.csr_matrix(a), sps.csr_matrix(b)

    result = hdot(a, b)

    assert np.ndim(result) == 0
    assert not isinstance(result, np.matrix)
    np.testing.assert_allclose(result, _truth(a, b), rtol=RTOL, atol=ATOL)


@pytest.fixture
def device_backend(monkeypatch):
    """The device stand-in as the active backend."""
    install_device_backend(monkeypatch)


@pytest.fixture
def cupy_backend(monkeypatch):
    """CuPy's backend, where CuPy and a device are present."""
    return install_cupy_backend(monkeypatch)


def _sparse_pair(fmt, seed):
    """A host sparse operand with stored zeros' complement, and a dense partner of the same shape."""
    a, b = _pair((6, 6), seed=seed)
    a[np.abs(a) < 1.0] = 0.0
    return sps.csr_matrix(a).asformat(fmt), b


class TestADeviceOperand:
    """`hdot.m` is sum(conj(A).*B,'all'), and MATLAB runs it on the GPU when either operand is a gpuArray, moving the
    host operand there and returning a gpuArray. hdot() moves only a host sparse operand's stored entries, never a
    dense state, and returns a device 0-d. The stand-in computes in NumPy, so the device answer must equal the host
    answer exactly, operation for operation."""

    @pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
    def test_a_host_sparse_first_beside_a_device_dense(self, device_backend, fmt):
        sparse, dense = _sparse_pair(fmt, seed=61_001)
        result = hdot(sparse, DeviceArray(dense))
        assert isinstance(result, DeviceArray) and result.ndim == 0
        assert result.array == hdot(sparse, dense)

    @pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
    def test_a_device_dense_first_beside_a_host_sparse(self, device_backend, fmt):
        sparse, dense = _sparse_pair(fmt, seed=61_002)
        result = hdot(DeviceArray(dense), sparse)
        assert isinstance(result, DeviceArray) and result.ndim == 0
        assert result.array == hdot(dense, sparse)

    def test_a_device_sparse_beside_a_device_dense(self, device_backend):
        sparse, dense = _sparse_pair('csr', seed=61_003)
        result = hdot(DeviceSparse(sparse), DeviceArray(dense))
        assert isinstance(result, DeviceArray) and result.ndim == 0
        assert result.array == hdot(sparse, dense)

    @pytest.mark.parametrize('device_first', [True, False])
    def test_a_host_dense_beside_a_device_dense(self, device_backend, device_first):
        a, b = _pair((5, 3), seed=61_004)
        if device_first:
            result, expected = hdot(DeviceArray(a), b), hdot(a, b)
        else:
            result, expected = hdot(a, DeviceArray(b)), hdot(a, b)
        assert isinstance(result, DeviceArray) and result.ndim == 0
        assert result.array == expected

    def test_an_all_zero_host_sparse_beside_a_device_dense_is_a_device_zero(self, device_backend):
        _, dense = _pair((4, 4), seed=61_005)
        result = hdot(sps.csr_matrix((4, 4), dtype=complex), DeviceArray(dense))
        assert isinstance(result, DeviceArray)
        assert result.array == 0

    def test_the_device_answer_stores_into_a_host_buffer(self, device_backend):
        """A caller's host buffer takes the device 0-d through its scalar conversion, as NumPy takes CuPy's."""
        sparse, dense = _sparse_pair('csc', seed=61_006)
        buffer = np.zeros(2, dtype=complex)
        buffer[1] = hdot(sparse, DeviceArray(dense))
        assert buffer[1] == hdot(sparse, dense)


class TestOnCuPy:
    """The same device paths on CuPy itself: cupy integer-array indexing, np.vdot dispatched to cupy.vdot, a cupyx CSR
    read through tocoo(), and a size-zero vdot. Skipped where CuPy or a device is absent."""

    @pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
    @pytest.mark.parametrize('sparse_first', [True, False])
    def test_a_host_sparse_beside_a_cupy_dense(self, cupy_backend, fmt, sparse_first):
        cupy = cupy_backend
        sparse, dense = _sparse_pair(fmt, seed=61_011)
        if sparse_first:
            result, expected = hdot(sparse, cupy.asarray(dense)), hdot(sparse, dense)
        else:
            result, expected = hdot(cupy.asarray(dense), sparse), hdot(dense, sparse)
        assert isinstance(result, cupy.ndarray) and result.ndim == 0
        np.testing.assert_allclose(cupy.asnumpy(result), expected, rtol=RTOL, atol=ATOL)

    def test_a_cupyx_sparse_beside_a_cupy_dense(self, cupy_backend):
        cupy = cupy_backend
        import cupyx.scipy.sparse

        sparse, dense = _sparse_pair('csr', seed=61_012)
        result = hdot(cupyx.scipy.sparse.csr_matrix(sparse), cupy.asarray(dense))
        assert isinstance(result, cupy.ndarray) and result.ndim == 0
        np.testing.assert_allclose(cupy.asnumpy(result), hdot(sparse, dense), rtol=RTOL, atol=ATOL)

    def test_a_host_dense_beside_a_cupy_dense(self, cupy_backend):
        cupy = cupy_backend
        a, b = _pair((5, 3), seed=61_013)
        result = hdot(a, cupy.asarray(b))
        assert isinstance(result, cupy.ndarray) and result.ndim == 0
        np.testing.assert_allclose(cupy.asnumpy(result), hdot(a, b), rtol=RTOL, atol=ATOL)

    def test_an_all_zero_host_sparse_beside_a_cupy_dense(self, cupy_backend):
        cupy = cupy_backend
        _, dense = _pair((4, 4), seed=61_014)
        result = hdot(sps.csr_matrix((4, 4), dtype=complex), cupy.asarray(dense))
        assert cupy.asnumpy(result) == 0
