"""Tests for kernel/overloads/polyadic/plus.py.

SCOPE31-PARTIAL: pins three behaviours: an opium operand is not dropped, the
affix branches leave the caller's operands alone, and `_grumble` takes NumPy
scalars as scalars.

Target: src/spintropy/kernel/overloads/polyadic/plus.py

**An opium operand is not zero.** `plus.m` takes its shortcuts on
`nnz(a)==0` / `nnz(b)==0`, and MATLAB dispatches `nnz` on an opium to the class
method in `@opium/opium.m`, which returns 1 unless `coeff==0`. A `_get_nnz` with
no `Opium` arm would fall through to `return 0`, so `P + Opium(4,1)` and
`Opium(4,1) + P` would silently return `P`.

**The affix branches copy the caller's objects.** The `.m`'s three affix
branches build `polyadic({{a},{b}})`, which in MATLAB holds copies, and
`simplify` then edits the nested terms. `simplify.py` edits a polyadic in
place, so with the caller's objects stored un-copied an opium prefix on the
caller's operand would be popped and absorbed into the result -- the sum right
and the operand without its factor.

Ground truth from MATLAB R2026a, with only the `@polyadic` and `@opium`
overloads on the path, no `create()`:

    P=polyadic({{A2,B2}});
    c1=P+opium(4,1); c2=opium(4,1)+P;
    class(c1), class(c2)                           ->  polyadic polyadic
    numel(c1.cores), numel(c2.cores)               ->  2 2
    norm(full(c1)-(kron(A2,B2)+eye(4)),1)          ->  0   (and the same for c2)
    c0=P+opium(4,0); class(c0), numel(c0.cores)    ->  polyadic 1
    norm(full(c0)-kron(A2,B2),1)                   ->  0
    isscalar(opium(4,2))                           ->  0
    q=prefix(opium(4,2),polyadic({{A2,B2}}));
    numel(q.prefix)                                ->  1

The last two lines establish that an opium prefix is an ordinary MATLAB object,
not an artefact of the Python classes: `prefix.m` attaches it, and value
semantics leave it on the caller's polyadic whatever `plus` does next.

**A NumPy scalar is a scalar.** `_get_size` reads `.shape`, which is `()` for a
NumPy scalar, so `_is_scalar_like` and `_get_nnz` must know NumPy scalars as
well as Python numbers, or `plus(P, np.int64(2))` raises `IndexError`. MATLAB
R2026a, with `kernel/` on the path, no `create()`:

    isscalar(int64(2)), nnz(int64(2)), isscalar(true), nnz(true)   ->  1 1 1 1
    c=int64(0)+P;   class(c), numel(c.cores)                       ->  polyadic 1

**The combined buffer is validated.** `plus.m` joins the core lists, and the
lists of stored dimensions and adjoints beside them, and calls `validate` on
the result before `simplify`. A non-zero scalar beside a 4x4 polyadic passes
the grumble and becomes a 1x1 term, which `validate` refuses. MATLAB R2025b,
with `small` the polyadic of one implicit core that applies a complex 2x3
matrix `A`:

    P+2, 2+P, P+single(2)                  ->  error 'terms in the buffered sum have different dimensions.'
    polyadic({{5}})+2                      ->  polyadic
    s=small+A;  numel(s.cores)             ->  2, a function handle term and then a matrix term
    s=A+small;                             ->  the same order
    (small+A)*ones(3,1), (small+small)*ones(3,1)   ->  2*A*ones(3,1)
    s=prefix(eye(2),small)+A               ->  2 terms, a function handle and a matrix
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.plus import plus
from spintropy.kernel.overloads.polyadic.prefix import prefix

A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [1.0, 0.0]])
M4 = np.arange(1.0, 17.0).reshape(4, 4, order='F')


def _dense(obj):
    """Whatever plus returned, as a dense array."""
    if isinstance(obj, Polyadic):
        return full(obj)
    return obj.toarray() if sps.issparse(obj) else np.asarray(obj)


def _opium_prefixed():
    """2*kron(A2,B2), carried as an opium prefix that simplify would absorb."""
    return prefix(Opium(4, 2), Polyadic([[A2, B2]]))


def test_polyadic_plus_opium_keeps_the_opium_term():
    """MATLAB: two sum terms, `full` = kron(A2,B2) + eye(4)."""
    c = plus(Polyadic([[A2, B2]]), Opium(4, 1))

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 2
    np.testing.assert_allclose(full(c), np.kron(A2, B2) + np.eye(4), rtol=0, atol=1e-14)


def test_opium_plus_polyadic_keeps_the_opium_term():
    """The other operand order, reached through `Polyadic.__radd__`."""
    c = Opium(4, 1) + Polyadic([[A2, B2]])

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 2
    np.testing.assert_allclose(full(c), np.kron(A2, B2) + np.eye(4), rtol=0, atol=1e-14)


def test_a_zero_coefficient_opium_still_takes_the_shortcut():
    """`nnz(opium(4,0))` is 0, so MATLAB returns `simplify(P)`: one term."""
    c = plus(Polyadic([[A2, B2]]), Opium(4, 0))

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 1
    np.testing.assert_allclose(full(c), np.kron(A2, B2), rtol=0, atol=1e-14)


def test_an_operand_of_unknown_type_is_not_treated_as_zero():
    """Anything `nnz` cannot count must raise, never vanish from the sum."""

    class Stranger:
        shape = (4, 4)

    with pytest.raises(TypeError):
        plus(Polyadic([[A2, B2]]), Stranger())


def test_polyadic_plus_prefixed_polyadic_leaves_both_operands_untouched():
    """The polyadic + polyadic affix branch."""
    a = _opium_prefixed()
    b = Polyadic([[3 * np.eye(2), B2]])
    a_before, b_before = full(a), full(b)

    c = plus(a, b)

    np.testing.assert_allclose(_dense(c), 2 * np.kron(A2, B2) + np.kron(3 * np.eye(2), B2), rtol=0, atol=1e-14)
    assert len(a.prefix) == 1
    np.testing.assert_allclose(full(a), a_before, rtol=0, atol=0)
    np.testing.assert_allclose(full(b), b_before, rtol=0, atol=0)


def test_matrix_plus_prefixed_polyadic_leaves_the_polyadic_untouched():
    """The matrix + polyadic affix branch."""
    b = _opium_prefixed()
    b_before = full(b)

    c = plus(M4, b)

    np.testing.assert_allclose(_dense(c), M4 + 2 * np.kron(A2, B2), rtol=0, atol=1e-13)
    assert len(b.prefix) == 1
    np.testing.assert_allclose(full(b), b_before, rtol=0, atol=0)


def test_prefixed_polyadic_plus_matrix_leaves_the_polyadic_untouched():
    """The polyadic + matrix affix branch."""
    a = _opium_prefixed()
    a_before = full(a)

    c = plus(a, M4)

    np.testing.assert_allclose(_dense(c), 2 * np.kron(A2, B2) + M4, rtol=0, atol=1e-13)
    assert len(a.prefix) == 1
    np.testing.assert_allclose(full(a), a_before, rtol=0, atol=0)


NUMPY_SCALARS = [np.int64(2), np.int32(2), np.float32(2.0), np.complex64(2.0 + 1.0j), np.bool_(True)]


@pytest.mark.parametrize('scalar', NUMPY_SCALARS + [2, 2.0, 2j], ids=lambda s: type(s).__name__)
def test_a_nonzero_scalar_beside_a_larger_polyadic_is_refused_by_validate(scalar):
    """A scalar is `isscalar` to the grumble and counts one non-zero in the shortcuts,
    so it becomes a 1x1 sum term, and the validation of the combined buffer refuses it.

    MATLAB R2025b refuses `P+2`, `2+P` and `P+single(2)` with this message.
    """
    with pytest.raises(ValueError, match='terms in the buffered sum have different dimensions'):
        plus(Polyadic([[A2, B2]]), scalar)
    with pytest.raises(ValueError, match='terms in the buffered sum have different dimensions'):
        plus(scalar, Polyadic([[A2, B2]]))


def test_a_scalar_beside_a_one_by_one_polyadic_is_a_term():
    """`polyadic({{5}})+2` is a polyadic in MATLAB: the two terms have the same dimensions."""
    c = plus(Polyadic([[np.array([[5.0]])]]), 2)

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 2
    assert np.array_equal(full(c), [[7.0]])


@pytest.mark.parametrize('number', [2, 2.0, np.float64(2.0), np.array(2.0)], ids=['int', 'float', 'numpy float', '0-d'])
@pytest.mark.parametrize('side', ['right', 'left'])
def test_a_number_beside_a_one_by_one_polyadic_is_a_core_that_multiplies(number, side):
    """`c=polyadic({{5}})+2`, MATLAB R2025b: two terms whose cores are 1x1 doubles, and `c*1`, `c*[1]` and
    `c*[1 2]` are 7, 7 and [7 14]. A number has no shape for a Kronecker product to read, so it is stored as the
    1x1 matrix it is in MATLAB."""
    one_by_one = Polyadic([[np.array([[5.0]])]])

    c = plus(one_by_one, number) if side == 'right' else plus(number, one_by_one)

    assert len(c.cores) == 2
    assert all(isinstance(term[0], np.ndarray) and term[0].shape == (1, 1) for term in c.cores)
    assert np.array_equal(mtimes(c, 1), [[7.0]])
    assert np.array_equal(mtimes(c, np.array([[1.0]])), [[7.0]])
    assert np.array_equal(mtimes(c, np.array([[1.0, 2.0]])), [[7.0, 14.0]])


def test_a_stored_number_is_a_copy_of_a_0d_array():
    """MATLAB passes by value: the 1x1 core made from a 0-d array is not a view of the caller's array."""
    number = np.array(2.0)

    c = plus(Polyadic([[np.array([[5.0]])]]), number)
    number[...] = 3.0

    assert c.cores[1][0][0, 0] == 2.0


@pytest.mark.parametrize('side', ['right', 'left'])
def test_a_single_number_beside_a_one_by_one_polyadic_is_a_single_core_whose_products_are_single(side):
    """`c=polyadic({{5}})+single(2)`, MATLAB R2025b: two terms whose cores are a 1x1 double and a 1x1 single, and
    `c*1` and `c*[1 2]` are of class single, 7 and [7 14]. On the left the number is appended last as well, by
    `plus.m`'s other branch, `c.cores=[b.cores {{a}}]`."""
    one_by_one = Polyadic([[np.array([[5.0]])]])

    c = plus(one_by_one, np.float32(2.0)) if side == 'right' else plus(np.float32(2.0), one_by_one)
    by_one = mtimes(c, 1)
    by_row = mtimes(c, np.array([[1.0, 2.0]]))

    assert [[core.dtype for core in term] for term in c.cores] == [[np.float64], [np.float32]]
    assert all(isinstance(term[0], np.ndarray) and term[0].shape == (1, 1) for term in c.cores)
    assert by_one.dtype == np.float32 and np.array_equal(by_one, [[7.0]])
    assert by_row.dtype == np.float32 and np.array_equal(by_row, [[7.0, 14.0]])


def _validations(monkeypatch):
    """Record the validations of a combined buffer, which the `nnz` shortcuts return before."""
    import spintropy.kernel.overloads.polyadic.validate as validate_module

    calls = []
    original = validate_module.validate

    def recording_validate(p):
        calls.append(p)
        return original(p)

    monkeypatch.setattr(validate_module, 'validate', recording_validate)
    return calls


@pytest.mark.parametrize('side', ['right', 'left'])
def test_a_sparse_matrix_scaled_to_zero_takes_the_shortcut(monkeypatch, side):
    """`P+speye(4)*0` and `speye(4)*0+P`, MATLAB R2025b: one term, by the `nnz` shortcut, which returns before a sum
    is built and validated. MATLAB's sparse matrices store no zeros, and SciPy keeps the four entries a zero scales,
    so the count is of non-zero elements."""
    zeroed = sps.eye(4, format='csr') * 0
    polyadic = Polyadic([[np.eye(2), B2]])
    calls = _validations(monkeypatch)

    c = plus(polyadic, zeroed) if side == 'right' else plus(zeroed, polyadic)

    assert zeroed.nnz == 4
    assert calls == []
    assert isinstance(c, Polyadic)
    assert len(c.cores) == 1
    np.testing.assert_array_equal(full(c), np.kron(np.eye(2), B2))


@pytest.mark.parametrize('side', ['right', 'left'])
def test_a_one_element_sparse_zero_beside_a_larger_polyadic_takes_the_shortcut(side):
    """`P+sparse(1)*0` and `sparse(1)*0+P`, MATLAB R2025b: a polyadic of one term, by the `nnz` shortcut. As a term
    of the sum, the 1x1 zero would fail the validation beside the 4x4 polyadic."""
    zeroed = sps.csr_matrix([[1.0]]) * 0
    polyadic = Polyadic([[np.eye(2), B2]])

    c = plus(polyadic, zeroed) if side == 'right' else plus(zeroed, polyadic)

    assert zeroed.nnz == 1
    assert isinstance(c, Polyadic)
    assert len(c.cores) == 1
    np.testing.assert_array_equal(full(c), np.kron(np.eye(2), B2))


@pytest.mark.parametrize('zero', [np.int64(0), np.float32(0.0), np.complex64(0.0)], ids=lambda s: type(s).__name__)
def test_a_zero_numpy_scalar_takes_the_shortcut(zero):
    """`nnz(int64(0))` is 0, so MATLAB returns `simplify(P)`: one term, measured."""
    c = plus(Polyadic([[A2, B2]]), zero)

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 1
    np.testing.assert_allclose(full(c), np.kron(A2, B2), rtol=0, atol=1e-14)


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _small():
    """The polyadic of one implicit core, which applies the 2x3 matrix A23."""
    return Polyadic([[{'action': lambda x: A23 @ x, 'adjoint': lambda x: A23.conj().T @ x, 'dims': [2, 3]}]])


def _metadata_is_aligned(c):
    """Every term has one stored dimension entry and one stored adjoint entry per core."""
    assert len(c.core_dims) == len(c.cores) and len(c.core_adj) == len(c.cores)
    for n in range(len(c.cores)):
        assert len(c.core_dims[n]) == len(c.cores[n]) and len(c.core_adj[n]) == len(c.cores[n])
        for k in range(len(c.cores[n])):
            assert (c.core_dims[n][k] is not None) == callable(c.cores[n][k])
            assert (c.core_adj[n][k] is not None) == callable(c.cores[n][k])


def test_polyadic_plus_matrix_keeps_the_implicit_metadata_aligned():
    """`small+A`: the implicit term first, then the matrix term, each with its metadata."""
    c = plus(_small(), A23)

    assert len(c.cores) == 2
    assert callable(c.cores[0][0]) and isinstance(c.cores[1][0], np.ndarray)
    assert c.core_dims == [[[2, 3]], [None]]
    _metadata_is_aligned(c)
    np.testing.assert_allclose(mtimes(c, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_matrix_plus_polyadic_appends_the_matrix_after_the_polyadics_terms():
    """`A+small`: MATLAB stores the polyadic's terms first here too."""
    c = plus(A23, _small())

    assert callable(c.cores[0][0]) and isinstance(c.cores[1][0], np.ndarray)
    assert c.core_dims == [[[2, 3]], [None]]
    _metadata_is_aligned(c)
    np.testing.assert_allclose(mtimes(c, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_polyadic_plus_polyadic_joins_the_metadata_of_both():
    """`small+small` and `small+polyadic({{A}})`: the stored dimensions and adjoints are joined with the cores."""
    both_implicit = plus(_small(), _small())
    mixed = plus(Polyadic([[A23]]), _small())

    assert both_implicit.core_dims == [[[2, 3]], [[2, 3]]]
    assert mixed.core_dims == [[None], [[2, 3]]]
    _metadata_is_aligned(both_implicit)
    _metadata_is_aligned(mixed)
    np.testing.assert_allclose(mtimes(both_implicit, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)
    np.testing.assert_allclose(mtimes(mixed, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_an_affixed_implicit_polyadic_plus_a_matrix_is_flattened_with_its_metadata():
    """`prefix(eye(2),small)+A`: two terms in MATLAB, a function handle and a matrix."""
    c = plus(prefix(np.eye(2), _small()), A23)

    assert len(c.cores) == 2
    assert callable(c.cores[0][0]) and isinstance(c.cores[1][0], np.ndarray)
    _metadata_is_aligned(c)
    np.testing.assert_allclose(mtimes(c, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_the_sum_leaves_the_callers_implicit_polyadics_as_they_were():
    """MATLAB passes both by value."""
    a, b = _small(), _small()

    plus(a, b)

    assert len(a.cores) == 1 and a.core_dims == [[[2, 3]]]
    assert len(b.cores) == 1 and b.core_dims == [[[2, 3]]]


def test_the_grumble_reads_the_stored_dimensions():
    """A 3x2 implicit polyadic beside a 2x3 one is refused by the grumble, on the sizes the constructor stored."""
    other = Polyadic([[{'action': lambda x: A23.T @ x, 'adjoint': lambda x: A23.conj() @ x, 'dims': [3, 2]}]])

    with pytest.raises(ValueError, match='operands must represent matrices of the same dimension'):
        plus(_small(), other)
