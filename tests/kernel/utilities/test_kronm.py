"""Tests for kronm, the product of an unopened Kronecker chain with a vector or a matrix.

Two references are used, and neither is the code under test. The bytes of every
result are compared with those of the permutation algorithm the module keeps
beside kronm, which permutes the operand into column-major order around every
product and is what kronm computed before its operand layouts changed. The values
are compared with the Kronecker product itself, formed with scipy.sparse.kron.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.kronm as kronm_module
from spintropy.kernel.overloads.opium.opium import Opium
from spintropy.kernel.overloads.polyadic.polyadic import Polyadic
from spintropy.kernel.utilities.kronm import _kronm_by_permutation, kronm

# The coefficients an opium takes in these tests: integer, real and complex units, and three others
OPIUM_COEFFS = [1, 1.0, 1 + 0j, 2.5, 0.3 - 1.7j, -1]

# The kinds of Kronecker factor the random lists draw from
FACTOR_KINDS = ['opium', 'opium_subclass', 'dense_real', 'dense_complex', 'csc', 'csr', 'polyadic']

# The kinds of x the random cases draw from
X_KINDS = ['1d', 'one_column', 'columns_c', 'columns_f', 'sparse']


class _PlainSubOpium(Opium):
    """An opium subclass that keeps the product of its base class."""


class _RecordingOpium(Opium):
    """An opium subclass with a product of its own, which records every operand it is given."""

    def __init__(self, dim: int, coeff: complex | float | int = 1) -> None:
        super().__init__(dim, coeff)
        self.operand_shapes: list[tuple[int, ...]] = []

    def __matmul__(self, other: Opium | np.ndarray | sps.spmatrix) -> Opium | np.ndarray | sps.spmatrix:
        # Record the call, and return a product that the base class would not give
        self.operand_shapes.append(tuple(other.shape))
        return -(self.coeff * other)


class _PassThrough:
    """A matrix-like unit operator whose product is its operand itself, not a copy of it."""

    def __init__(self, dim: int) -> None:
        self.shape = (dim, dim)

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        return other


class _ReturnsHeldArray:
    """A matrix-like factor whose product is an array it holds, whatever its operand: a memoised answer, say."""

    def __init__(self, dim: int, held: np.ndarray) -> None:
        self.shape = (dim, dim)
        self.held = held

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        return self.held


class _RecordingCSR(sps.csr_matrix):
    """A CSR matrix that records the layout of every dense operand its dot product is given."""

    operand_flags: list[tuple[bool, bool]] = []

    def dot(self, other: np.ndarray) -> np.ndarray:
        _RecordingCSR.operand_flags.append((bool(other.flags['C_CONTIGUOUS']), bool(other.flags['F_CONTIGUOUS'])))
        return super().dot(other)


def _random_dense(rng: np.random.Generator, rows: int, cols: int, is_complex: bool) -> np.ndarray:
    """A dense random matrix, real or complex."""
    mat = rng.standard_normal((rows, cols))
    if is_complex:
        mat = mat + 1j * rng.standard_normal((rows, cols))
    return mat


def _dense_of(factor: object) -> np.ndarray:
    """The dense matrix an opium, a pass-through, a sparse or a dense factor stands for."""
    if isinstance(factor, _RecordingOpium):
        return -factor.coeff * np.eye(factor.dim)
    if isinstance(factor, Opium):
        return factor.coeff * np.eye(factor.dim)
    if isinstance(factor, _PassThrough):
        return np.eye(factor.shape[0])
    if sps.issparse(factor):
        return factor.toarray()
    return np.asarray(factor)


def _random_factor(rng: np.random.Generator, kind: str, rows: int, cols: int) -> tuple[object, np.ndarray]:
    """One Kronecker factor of the given kind, with the dense matrix it stands for."""

    # Opia, plain and subclassed, are square whatever the column count asked for
    if kind in ('opium', 'opium_subclass'):
        coeff = OPIUM_COEFFS[rng.integers(len(OPIUM_COEFFS))]
        factor = Opium(rows, coeff) if kind == 'opium' else _PlainSubOpium(rows, coeff)
        return factor, coeff * np.eye(rows)

    # Dense factors
    if kind in ('dense_real', 'dense_complex'):
        mat = _random_dense(rng, rows, cols, kind == 'dense_complex')
        return mat, mat

    # A polyadic of one term, a dense matrix times a unit of dimension two
    if kind == 'polyadic':
        mat = _random_dense(rng, rows, cols, bool(rng.integers(2)))
        coeff = OPIUM_COEFFS[rng.integers(len(OPIUM_COEFFS))]
        factor = Polyadic([[mat, Opium(2, coeff)]])
        return factor, np.kron(mat, coeff * np.eye(2))

    # Sparse factors, at one of three densities, real or complex
    density = [0.1, 0.4, 1.0][rng.integers(3)]
    mat = _random_dense(rng, rows, cols, bool(rng.integers(2))) * (rng.random((rows, cols)) < density)
    factor = sps.csc_matrix(mat) if kind == 'csc' else sps.csr_matrix(mat)
    return factor, mat


def _random_x(rng: np.random.Generator, kind: str, nrows: int, is_complex: bool) -> np.ndarray | sps.spmatrix:
    """A random x of the given kind, with a tenth of its entries set to negative zero."""

    # Column count by kind
    ncols = 1 if kind in ('1d', 'one_column') else int(rng.integers(2, 5))
    x = _random_dense(rng, nrows, ncols, is_complex)

    # Signed zeros, whose sign the products must carry
    x[rng.random(x.shape) < 0.1] = -0.0

    # Shape and layout by kind
    if kind == '1d':
        return x.ravel()
    if kind == 'columns_f':
        return np.asfortranarray(x)
    if kind == 'sparse':
        return sps.csc_matrix(x)
    return x


def _random_case(rng: np.random.Generator) -> tuple[list, list, np.ndarray | sps.spmatrix]:
    """A random factor list of one to four factors, the dense matrices it stands for, and an x."""

    # Factors, with a dimension of one now and then
    nmats = int(rng.integers(1, 5))
    factors, dense = [], []
    for _ in range(nmats):
        kind = FACTOR_KINDS[rng.integers(len(FACTOR_KINDS))]
        rows = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.3, 0.25, 0.2, 0.2]))
        cols = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.3, 0.25, 0.2, 0.2]))
        factor, mat = _random_factor(rng, kind, rows, cols)
        factors.append(factor)
        dense.append(mat)

    # An x of matching row count
    nrows = int(np.prod([mat.shape[1] for mat in dense]))
    x = _random_x(rng, X_KINDS[rng.integers(len(X_KINDS))], nrows, bool(rng.integers(4)))
    return factors, dense, x


def _kron_reference(dense: list, x: np.ndarray | sps.spmatrix) -> np.ndarray:
    """The Kronecker product of the dense factors, formed by scipy, applied to x."""
    chain = functools.reduce(lambda a, b: sps.kron(a, b, format='csr'), [sps.csr_matrix(mat) for mat in dense])
    x_dense = x.toarray() if sps.issparse(x) else x
    return np.asarray(chain @ x_dense)


def _layout(array: np.ndarray) -> tuple:
    """Everything about an array but its values: type, dtype, shape, contiguity, and the strides that are read.

    The stride of an axis of extent one is never used to address an element, so it is left out.
    """
    strides = tuple(stride for stride, extent in zip(array.strides, array.shape) if extent > 1)
    return (
        type(array),
        array.dtype,
        array.shape,
        bool(array.flags['C_CONTIGUOUS']),
        bool(array.flags['F_CONTIGUOUS']),
        strides,
    )


def _assert_same_bytes(new: np.ndarray, old: np.ndarray, label: str) -> None:
    """The two results are the same array: layout and bytes."""
    assert _layout(new) == _layout(old), f'{label}: layout {_layout(new)} against {_layout(old)}'
    assert new.tobytes() == old.tobytes(), f'{label}: the bytes differ'


def _snapshot(x: np.ndarray | sps.spmatrix) -> tuple:
    """What x holds, to the byte, so that a write into it can be seen."""
    if sps.issparse(x):
        return (x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes())
    return (x.dtype, x.shape, x.strides, x.tobytes())


def _shares_memory(result: np.ndarray, x: np.ndarray | sps.spmatrix) -> bool:
    """Whether result shares memory with x, or with any of a sparse x's arrays."""
    if sps.issparse(x):
        return any(np.may_share_memory(result, part) for part in (x.data, x.indices, x.indptr))
    return bool(np.may_share_memory(result, x))


def _x_of_kind(kind: str, columns: np.ndarray) -> np.ndarray:
    """A 1-D x, one column, or several columns in C or F order, cut from the same values."""
    return {
        '1d': columns[:, 0].copy(),
        'one column': columns[:, :1].copy(),
        'columns C': np.ascontiguousarray(columns),
        'columns F': np.asfortranarray(columns),
    }[kind]


@pytest.mark.parametrize('seed', range(8))
def test_random_lists_give_the_bytes_of_the_permutation_algorithm(seed):
    """Over random factor lists and x, kronm returns what the permutation algorithm returns, byte for byte."""
    rng = np.random.default_rng(20261116 + seed)
    for case in range(150):
        factors, _, x = _random_case(rng)
        before = _snapshot(x)
        old = _kronm_by_permutation(factors, x)
        new = kronm(factors, x)
        _assert_same_bytes(new, old, f'seed {seed} case {case}')
        assert _snapshot(x) == before, f'seed {seed} case {case}: x was written'
        assert not _shares_memory(new, x), f'seed {seed} case {case}: the result aliases x'


@pytest.mark.parametrize('seed', range(4))
def test_random_lists_give_the_kronecker_product(seed):
    """Over random factor lists and x, kronm agrees with the Kronecker product formed by scipy, to round-off."""
    rng = np.random.default_rng(7000 + seed)
    for case in range(60):
        factors, dense, x = _random_case(rng)
        result = kronm(factors, x)
        reference = _kron_reference(dense, x)
        if not sps.issparse(x) and x.ndim == 1:
            reference = reference.ravel()
        assert result.shape == reference.shape, f'seed {seed} case {case}'
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12, err_msg=f'seed {seed} case {case}')


def _structured_lists() -> list:
    """Factor lists with opia in every position, with each coefficient, and real factors around them."""
    rng = np.random.default_rng(31)
    dense_a = rng.standard_normal((3, 4))
    dense_b = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    sparse_c = sps.csr_matrix(rng.standard_normal((4, 3)) * (rng.random((4, 3)) < 0.5))
    sparse_d = sps.csc_matrix(rng.standard_normal((3, 3)))
    lists = []
    for coeff in OPIUM_COEFFS:
        lists += [
            (f'opium {coeff} first', [Opium(3, coeff), dense_a]),
            (f'opium {coeff} last', [dense_a, Opium(3, coeff)]),
            (f'opium {coeff} between', [sparse_c, Opium(2, coeff), dense_a]),
            (f'opia {coeff} around', [Opium(2, coeff), sparse_d, Opium(3, coeff)]),
            (f'opia {coeff} after', [dense_b, Opium(2, coeff), Opium(3, coeff)]),
            (f'opia {coeff} before', [Opium(2, coeff), Opium(3, coeff), sparse_c]),
            (f'all opia {coeff}', [Opium(2, coeff), Opium(3, 2.5)]),
            (f'one opium {coeff}', [Opium(4, coeff)]),
        ]
    lists += [
        ('dense alone', [dense_a]),
        ('sparse alone', [sparse_c]),
        ('dense and sparse', [dense_b, sparse_c, dense_a]),
    ]
    return lists


@pytest.mark.parametrize('label, factors', _structured_lists())
@pytest.mark.parametrize('is_complex', [False, True])
@pytest.mark.parametrize('x_kind', ['1d', 'one column', 'columns C', 'columns F'])
def test_opia_in_every_position_give_the_bytes_and_leave_x_alone(label, factors, is_complex, x_kind):
    """With an opium first, last, between, or alone, kronm gives the old bytes, never writes x and never aliases it."""
    nrows = int(np.prod([factor.shape[1] for factor in factors]))
    columns = _random_dense(np.random.default_rng(nrows), nrows, 3, is_complex)
    columns[::2, :] = -0.0
    x = _x_of_kind(x_kind, columns)
    before = _snapshot(x)
    old = _kronm_by_permutation(factors, x)
    new = kronm(factors, x)
    _assert_same_bytes(new, old, label)
    assert _snapshot(x) == before, f'{label}: x was written'
    assert not _shares_memory(new, x), f'{label}: the result aliases x'

    # A write into the result reaches nothing of the caller's
    new[...] = 7
    assert _snapshot(x) == before, f'{label}: a write into the result reached x'


@pytest.mark.parametrize(
    'label, factors',
    [
        ('pass-through alone', [_PassThrough(6)]),
        ('opium after a pass-through', [Opium(3, 2.5), _PassThrough(4)]),
        ('unit opium after a pass-through', [Opium(3, 1.0), _PassThrough(4)]),
        ('pass-through after an opium', [_PassThrough(4), Opium(3, 2.5)]),
        ('pass-throughs and dense', [_PassThrough(2), np.eye(3), _PassThrough(2)]),
    ],
)
@pytest.mark.parametrize('x_kind', ['1d', 'one column', 'columns C', 'columns F'])
def test_a_factor_that_returns_its_operand_still_gives_a_new_array(label, factors, x_kind):
    """A factor whose product is its operand itself never makes kronm write x or return a view of it."""
    nrows = int(np.prod([factor.shape[1] for factor in factors]))
    columns = np.random.default_rng(5).standard_normal((nrows, 3))
    columns[0, :] = -0.0
    x = _x_of_kind(x_kind, columns)
    before = _snapshot(x)
    result = kronm(factors, x)
    assert _snapshot(x) == before, f'{label}: x was written'
    assert not _shares_memory(result, x), f'{label}: the result aliases x'

    # The values are the chain's own: a pass-through is a unit matrix
    reference = _kron_reference([_dense_of(factor) for factor in factors], x)
    np.testing.assert_allclose(result, reference.reshape(result.shape), rtol=1e-14, atol=0)


@pytest.mark.parametrize('coeff', [2.5, -1, 0.3 - 1.7j])
@pytest.mark.parametrize('x_kind', ['1d', 'columns C'])
def test_a_factor_whose_product_is_the_callers_own_array_leaves_it_alone(coeff, x_kind):
    """When a product comes back as the very array the caller passed, a later opium scales a copy, never x.

    The product has the size the factor's shape implies but not its shape, which no well-formed factor
    returns; x must survive it all the same.
    """
    x = _x_of_kind(x_kind, np.random.default_rng(13).standard_normal((6, 2)))
    before = _snapshot(x)
    result = kronm([Opium(2, coeff), _ReturnsHeldArray(3, x)], x)
    assert _snapshot(x) == before, 'x was written'
    assert not _shares_memory(result, x), 'the result aliases x'


@pytest.mark.parametrize(
    'label, make_factors',
    [
        ('subclass first', lambda sub, rng: [sub, rng.standard_normal((2, 3))]),
        ('subclass last', lambda sub, rng: [rng.standard_normal((2, 3)), sub]),
        ('subclass between', lambda sub, rng: [sps.csr_matrix(rng.standard_normal((2, 2))), sub, np.eye(2)]),
        ('subclass beside an opium', lambda sub, rng: [Opium(2, 2.5), sub, rng.standard_normal((3, 2))]),
    ],
)
def test_an_opium_subclass_with_its_own_product_is_asked_for_it(label, make_factors):
    """An opium subclass whose class defines its own product has that product used, never the unit's scaling."""
    rng = np.random.default_rng(11)
    sub = _RecordingOpium(3, 2.5)
    factors = make_factors(sub, rng)
    nrows = int(np.prod([factor.shape[1] for factor in factors]))
    x = rng.standard_normal((nrows, 2))
    result = kronm(factors, x)
    assert sub.operand_shapes, f'{label}: the subclass product was never called'

    # The result is the chain with the subclass standing for minus its coefficient times a unit
    reference = _kron_reference([_dense_of(factor) for factor in factors], x)
    np.testing.assert_allclose(result, reference, rtol=1e-13, atol=1e-13)

    # And the bytes are the permutation algorithm's, which asks the subclass too
    _assert_same_bytes(result, _kronm_by_permutation(factors, x), label)


def _dense_square(dim: int) -> np.ndarray:
    """A square matrix with no entry of zero or one."""
    return np.arange(2.0, dim * dim + 2).reshape(dim, dim)


@pytest.mark.parametrize(
    'label, factors, takes_fallback',
    [
        ('an empty list', [], 'always'),
        ('a factor of one row', [np.ones((1, 3)), _dense_square(2)], 'always'),
        ('a factor of one column', [_dense_square(2), np.ones((3, 1))], 'always'),
        (
            'a sparse factor of one by one',
            [sps.csr_matrix(_dense_square(2)), sps.csr_matrix(np.ones((1, 1)))],
            'always',
        ),
        ('an opium of dimension one', [Opium(1, 2.5), _dense_square(3)], 'always'),
        ('a lone opium', [Opium(4, 2.5)], 'always'),
        ('all opia', [Opium(2, 2.5), Opium(3, -1)], 'always'),
        ('all opia, a subclass among them', [_RecordingOpium(2, 2.5), Opium(3, 1)], 'always'),
        ('a subclass first, then two opia', [_RecordingOpium(2, 2.5), Opium(2, 1), Opium(3, -1)], 'always'),
        ('a dense factor, then two opia', [_dense_square(3), Opium(2, 2.5), Opium(3, -1)], 'one column'),
        (
            'a dense factor, then three opia',
            [np.ones((2, 3)), Opium(2, 1), Opium(3, 1.0), Opium(2, 0.3 - 1.7j)],
            'one column',
        ),
        (
            'a polyadic, then two opia',
            [Polyadic([[_dense_square(2), _dense_square(2)]]), Opium(2, 1), Opium(3, 2.5)],
            'one column',
        ),
        ('a pass-through, then two opia', [_PassThrough(3), Opium(2, 2.5), Opium(2, -1)], 'one column'),
        ('a lone dense factor', [_dense_square(3)], 'never'),
        ('a lone sparse factor', [sps.csc_matrix(_dense_square(3))], 'never'),
        ('an opium and a dense factor', [Opium(2, 2.5), _dense_square(3)], 'never'),
        ('a dense factor, then one opium', [_dense_square(3), Opium(2, 2.5)], 'never'),
        ('a sparse factor, then two opia', [sps.csr_matrix(_dense_square(3)), Opium(2, 2.5), Opium(3, -1)], 'never'),
        ('a dense factor, a subclass, an opium', [_dense_square(3), _RecordingOpium(2, 2.5), Opium(3, -1)], 'never'),
        ('two opia, then a dense factor', [Opium(2, 2.5), Opium(3, -1), _dense_square(2)], 'never'),
        (
            'a dense factor, two opia, a dense factor',
            [_dense_square(2), Opium(2, 2.5), Opium(3, -1), _dense_square(2)],
            'never',
        ),
        ('mixed, rectangular', [np.ones((2, 3)), sps.csc_matrix(np.ones((4, 2))), Opium(2, 1)], 'never'),
        ('a polyadic', [Polyadic([[_dense_square(2), _dense_square(2)]]), _dense_square(2)], 'never'),
    ],
)
@pytest.mark.parametrize('x_kind', ['1d', 'one column', 'columns C', 'columns F'])
def test_the_permutation_algorithm_is_taken_exactly_where_its_condition_says(
    monkeypatch, label, factors, takes_fallback, x_kind
):
    """The permutation algorithm runs for an empty list, a dimension of one, opia alone, or one column through
    a factor that is not sparse followed by two or more opia with Opium's own product; and only then."""
    calls = []
    original = kronm_module._kronm_by_permutation

    # Record every call into the permutation algorithm, and let it run
    def spy(q, x):
        calls.append(len(q))
        return original(q, x)

    monkeypatch.setattr(kronm_module, '_kronm_by_permutation', spy)
    nrows = int(np.prod([factor.shape[1] for factor in factors]))
    x = _x_of_kind(x_kind, np.random.default_rng(3).standard_normal((nrows, 3)))
    result = kronm(factors, x)
    one_column = x_kind in ('1d', 'one column')
    expected = takes_fallback == 'always' or (takes_fallback == 'one column' and one_column)
    assert len(calls) == int(expected), f'{label}: {len(calls)} calls into the permutation algorithm'

    # Either way, the bytes are the permutation algorithm's
    _assert_same_bytes(result, original(factors, x), label)


@pytest.mark.parametrize(
    'x, shape',
    [
        (np.arange(1.0, 4.0).reshape(1, 3), (1, 3)),
        (np.array([-0.0]), (1,)),
        (np.array([[2.5 - 1j]]), (1, 1)),
    ],
)
def test_an_empty_list_returns_x_as_the_permutation_algorithm_does(x, shape):
    """An empty factor list is a unit of dimension one: the result has x's shape and values, and x is not written."""
    before = _snapshot(x)
    result = kronm([], x)
    assert result.shape == shape
    _assert_same_bytes(result, _kronm_by_permutation([], x), f'empty list, x of shape {x.shape}')
    assert result.tobytes() == x.tobytes()
    assert _snapshot(x) == before


class _RecordingDense:
    """A dense factor that records the layout of every operand its product is given."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.shape = matrix.shape
        self.operand_layouts: list[tuple] = []

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        # Record the operand's layout, then multiply
        self.operand_layouts.append(_layout(other))
        return self.matrix @ other


@pytest.mark.parametrize('x_kind', ['1d', 'one column', 'columns F'])
@pytest.mark.parametrize(
    'label, opia',
    [
        ('two opia', [Opium(2, 2.5), Opium(3, -1)]),
        ('two unit opia', [Opium(2, 1), Opium(3, 1.0)]),
        ('three opia, one complex', [Opium(2, 1), Opium(3, 0.3 - 1.7j), Opium(2, 2.5)]),
    ],
)
def test_one_column_through_a_factor_and_opia_hands_it_the_permutation_algorithms_operand(label, opia, x_kind):
    """A factor followed only by opia is handed the operand, shape and layout, the permutation algorithm hands it."""
    rng = np.random.default_rng(37)
    nrows = 3 * int(np.prod([opium.dim for opium in opia]))
    x = _x_of_kind(x_kind, rng.standard_normal((nrows, 3)))
    first_new = _RecordingDense(rng.standard_normal((4, 3)))
    first_old = _RecordingDense(first_new.matrix)
    new = kronm([first_new, *opia], x)
    old = _kronm_by_permutation([first_old, *opia], x)
    assert first_new.operand_layouts == first_old.operand_layouts, f'{label}, {x_kind}'
    _assert_same_bytes(new, old, f'{label}, {x_kind}')


@pytest.mark.parametrize('x_kind', ['1d', 'columns C', 'columns F'])
def test_a_sparse_factor_is_handed_a_row_major_operand(x_kind):
    """Every sparse factor's dot product is given a C-contiguous operand, which scipy reads without copying."""
    rng = np.random.default_rng(17)
    factors = [
        _RecordingCSR(rng.standard_normal((3, 3))),
        rng.standard_normal((2, 4)),
        _RecordingCSR(rng.standard_normal((4, 2))),
        Opium(3, 2.5),
    ]
    nrows = int(np.prod([factor.shape[1] for factor in factors]))
    x = _x_of_kind(x_kind, rng.standard_normal((nrows, 3)))
    _RecordingCSR.operand_flags = []
    result = kronm(factors, x)
    assert len(_RecordingCSR.operand_flags) == 2
    assert all(c_contiguous for c_contiguous, _ in _RecordingCSR.operand_flags), _RecordingCSR.operand_flags

    # The bytes are the permutation algorithm's
    _assert_same_bytes(result, _kronm_by_permutation(factors, x), x_kind)


def _real_polyadic_case() -> tuple[list, np.ndarray]:
    """A polyadic applied last whose product, real in value, comes back as the real part of a complex array."""
    rng = np.random.default_rng(29)
    polyadic = Polyadic([[rng.standard_normal((2, 5)), Opium(2, 1 + 0j)]])
    x = np.asfortranarray(rng.standard_normal((10, 2)))
    return [polyadic], x


def test_a_polyadic_applied_last_gives_the_values_and_leaves_x_alone():
    """A polyadic whose product is a strided view gives the Kronecker product's values, and never aliases x."""
    factors, x = _real_polyadic_case()
    before = _snapshot(x)
    new = kronm(factors, x)
    assert _snapshot(x) == before
    assert not np.may_share_memory(new, x)
    np.testing.assert_allclose(new, np.kron(factors[0].cores[0][0], np.eye(2)) @ x, rtol=1e-13, atol=1e-13)


def test_a_polyadic_applied_last_keeps_the_layout_of_the_permutation_algorithm():
    """The layout of the result, contiguity and strides, is that of the permutation algorithm."""
    factors, x = _real_polyadic_case()
    old = _kronm_by_permutation(factors, x)
    assert not old.flags['C_CONTIGUOUS'] and not old.flags['F_CONTIGUOUS'], 'the case no longer makes a strided view'
    _assert_same_bytes(kronm(factors, x), old, 'polyadic applied last')


def test_a_sparse_x_is_densified_and_left_alone():
    """A sparse x gives the bytes the permutation algorithm gives, and is not written."""
    rng = np.random.default_rng(23)
    factors = [rng.standard_normal((3, 2)), Opium(2, 0.3 - 1.7j), sps.csr_matrix(rng.standard_normal((2, 3)))]
    x = sps.csc_matrix(rng.standard_normal((12, 2)) * (rng.random((12, 2)) < 0.5))
    before = _snapshot(x)
    result = kronm(factors, x)
    _assert_same_bytes(result, _kronm_by_permutation(factors, x), 'sparse x')
    assert _snapshot(x) == before
    reference = _kron_reference([_dense_of(factor) for factor in factors], x)
    np.testing.assert_allclose(result, reference, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    'q, x, message',
    [
        (np.eye(2), np.ones(2), 'Q must be a cell array.'),
        ([np.eye(2), 'not a matrix'], np.ones(4), 'Q must be a cell array of matrices.'),
        ([np.ones(2)], np.ones(2), 'Q must be a cell array of matrices.'),
        ([np.eye(2)], [1.0, 2.0], 'x must be numeric.'),
    ],
)
def test_grumble_refuses_bad_input(q, x, message):
    """kronm refuses a q that is not a list of matrices and an x that is not numeric."""
    with pytest.raises(ValueError, match=message):
        kronm(q, x)
