"""Tests for kernel/overloads/polyadic/kron.py.

Target: src/spintropy/kernel/overloads/polyadic/kron.py

`kron` has three branches: append a matrix to every core list of a polyadic
on the left, prepend a matrix to every core list of a polyadic on the right, or
nest both operands as one term, `polyadic({{a,b}})`. The first two require BOTH
affixes to be empty. Testing only the affix on the side the matrix is added to,

    if isa(a,'polyadic')&&(~isa(b,'polyadic'))&&isempty(a.suffix)
    elseif (~isa(a,'polyadic'))&&isa(b,'polyadic')&&isempty(b.prefix)

would send a polyadic `L*P` with a prefix and no suffix to the first branch:
the matrix is appended to the cores, the core product grows, and the prefix
`L`, whose column count matched the old core product, no longer fits.
`simplify` does not check dimensions, so the object comes back silently and the
first `full()` or `Q @ x` raises a dimension mismatch. `P*R` with a suffix goes
wrong the same way through the second branch, and its first `Q @ x` raises a
reshape `ValueError` instead. An affixed operand is nested whole, so its
affixes act on it alone.

Affixed operands are built with `@` against a scipy sparse matrix, which hands
the product to `Polyadic.__rmatmul__`/`__matmul__` and so attaches the prefix
or suffix, as `polyadic/mtimes.m` does for `sparse*polyadic`.

**Value semantics.** MATLAB passes `a` and `b` by value, so `kron.m` edits
copies and `polyadic({{a,b}})` nests copies: the caller's operands never change.
`simplify` edits the polyadic it is given in place, absorbing an opium affix
into the cores and replacing a unit core by an `Opium`, so every branch of
`kron.py`, the nest branch included, hands it deep copies. The operands used
for this are the ones `simplify` would edit.

The structure and value assertions here were written from the code under test.
A pinned MATLAB R2026a probe of the same operand kinds, in both orders and with
two polyadics, found every caller's operand unchanged. The physics oracle
`src/spintropy/tests/kernel/test_polyadic_kron.py` is the value comparison
against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full as poly_full
from spintropy.kernel.overloads.polyadic.kron import kron
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.prefix import prefix as polyadic_prefix

_RNG = np.random.default_rng(561)


def _cplx(m, n):
    """A deterministic complex m x n matrix."""

    return _RNG.standard_normal((m, n)) + 1j * _RNG.standard_normal((m, n))


A, C = _cplx(2, 2), _cplx(2, 2)
B, D = _cplx(3, 3), _cplx(3, 3)
EXT = _cplx(2, 3)
L1 = sps.csc_matrix(_cplx(5, 6))
L2 = sps.csc_matrix(_cplx(7, 5))
R1 = sps.csc_matrix(_cplx(6, 4))
R2 = sps.csc_matrix(_cplx(4, 8))
BASE = np.kron(A, B) + np.kron(C, D)


def _polyadic():
    """A fresh two-term polyadic, kron(A,B) + kron(C,D), 6 x 6."""

    return Polyadic([[A, B], [C, D]])


def _affixed(shape):
    """An affixed polyadic, its dense value, and its (prefix, suffix) counts."""

    P = _polyadic()
    L1d, L2d, R1d, R2d = (m.toarray() for m in (L1, L2, R1, R2))
    table = {
        'prefix': (lambda: L1 @ P, L1d @ BASE, (1, 0)),
        'two prefixes': (lambda: L2 @ (L1 @ P), L2d @ L1d @ BASE, (2, 0)),
        'suffix': (lambda: P @ R1, BASE @ R1d, (0, 1)),
        'two suffixes': (lambda: P @ R1 @ R2, BASE @ R1d @ R2d, (0, 2)),
        'both': (lambda: L2 @ (L1 @ P) @ R1 @ R2, L2d @ L1d @ BASE @ R1d @ R2d, (2, 2)),
    }
    build, dense, counts = table[shape]
    return build(), dense, counts


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('shape', ['prefix', 'two prefixes', 'suffix', 'two suffixes', 'both'])
def test_an_affixed_operand_is_nested(shape, order):
    """`isempty(a.prefix)&&isempty(a.suffix)` and its mirror: any affix sends the operand to the nest branch."""

    obj, dense, (npre, nsuf) = _affixed(shape)
    assert (len(obj.prefix), len(obj.suffix)) == (npre, nsuf)
    if order == 1:
        Q, ref, where = kron(obj, EXT), np.kron(dense, EXT), 0
    else:
        Q, ref, where = kron(EXT, obj), np.kron(EXT, dense), 1

    # One nested term, the affixed operand kept whole, and no affix on the outside
    assert isinstance(Q, Polyadic)
    assert len(Q.cores) == 1 and len(Q.cores[0]) == 2
    assert len(Q.prefix) == 0 and len(Q.suffix) == 0
    inner = Q.cores[0][where]
    assert isinstance(inner, Polyadic)
    assert (len(inner.prefix), len(inner.suffix)) == (npre, nsuf)
    assert np.array_equal(Q.cores[0][1 - where], EXT)

    # The value, expanded and applied
    x = _cplx(ref.shape[1], 2)
    assert np.allclose(poly_full(Q), ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(Q @ x, ref @ x, rtol=1e-12, atol=1e-12)


def test_an_unaffixed_operand_extends_its_core_lists():
    """The first two branches are still taken when there is no affix at all."""

    P = _polyadic()

    # A polyadic on the left gets the matrix appended to every term
    Q = kron(P, EXT)
    assert [len(term) for term in Q.cores] == [3, 3]
    assert all(np.array_equal(term[-1], EXT) for term in Q.cores)
    assert np.allclose(poly_full(Q), np.kron(BASE, EXT), rtol=1e-12, atol=1e-12)

    # A polyadic on the right gets the matrix prepended to every term
    Q = kron(EXT, P)
    assert [len(term) for term in Q.cores] == [3, 3]
    assert all(np.array_equal(term[0], EXT) for term in Q.cores)
    assert np.allclose(poly_full(Q), np.kron(EXT, BASE), rtol=1e-12, atol=1e-12)


def test_the_core_list_branches_copy_the_operand():
    """MATLAB edits a value copy; appending or prepending must not grow the caller's core lists."""

    P = _polyadic()
    kron(P, EXT)
    kron(EXT, P)
    assert [len(term) for term in P.cores] == [2, 2]


def _record(obj):
    """Everything a polyadic stores, class by class and value by value, as nested tuples."""

    if isinstance(obj, Polyadic):
        return (
            'Polyadic',
            tuple(_record(m) for m in obj.prefix),
            tuple(tuple(_record(m) for m in term) for term in obj.cores),
            tuple(_record(m) for m in obj.suffix),
        )
    if isinstance(obj, Opium):
        return ('Opium', obj.dim, obj.coeff)
    if sps.issparse(obj):
        obj = obj.toarray()
    return (type(obj).__name__, obj.shape, obj.dtype.str, obj.tolist())


# Operands that `simplify` edits: it absorbs an opium affix, and swaps a unit core for an Opium
EDITABLE = {
    'opium prefix': lambda: prefix(Opium(6, 2), _polyadic()),
    'opium suffix': lambda: suffix(_polyadic(), Opium(6, 2)),
    'unit core under a prefix': lambda: prefix(L1, Polyadic([[np.eye(2), B]])),
}


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('operand', list(EDITABLE))
def test_the_callers_operand_is_left_exactly_as_it_was(operand, order):
    """The caller's polyadic keeps its affixes, its cores and its value, in either operand order."""

    obj = EDITABLE[operand]()
    record, value = _record(obj), poly_full(obj)
    if order == 1:
        Q, ref = kron(obj, EXT), np.kron(value, EXT)
    else:
        Q, ref = kron(EXT, obj), np.kron(EXT, value)

    # The product is right
    assert np.allclose(poly_full(Q), ref, rtol=1e-12, atol=1e-12)

    # The caller's operand is untouched, down to the class of each stored factor
    assert _record(obj) == record
    assert np.array_equal(poly_full(obj), value)


def test_two_polyadic_operands_are_both_left_as_they_were():
    """`kron(P1, P2)` always nests, and neither caller's polyadic may change."""

    a, b = EDITABLE['opium prefix'](), EDITABLE['opium suffix']()
    records, values = (_record(a), _record(b)), (poly_full(a), poly_full(b))
    Q = kron(a, b)
    assert np.allclose(poly_full(Q), np.kron(*values), rtol=1e-12, atol=1e-12)
    assert (_record(a), _record(b)) == records
    assert np.array_equal(poly_full(a), values[0]) and np.array_equal(poly_full(b), values[1])


# An opium operand: `isnumeric(opium)` is true, so kron.m's grumble passes it. MATLAB R2025b, with
# Q=polyadic({{A2,[1 1;0 1]}}): kron(Q,opium(3,2)) has 3 cores, the last an opium; kron(opium(3,2),Q)
# has 3 cores, the first an opium; kron(polyadic({{A2}}),opium(3,1)) has 2 cores; a prefixed operand
# nests. Each `full` equals the dense Kronecker product, to 0 in the 1-norm.
A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
TRIANGLE = np.array([[1.0, 1.0], [0.0, 1.0]])
TWO_CORE = np.kron(A2, TRIANGLE)


def test_an_opium_on_the_right_is_appended_to_the_core_list():
    """`kron(Q,opium(3,2))`: the opium stays an opium, and the value is the dense product."""

    Q = kron(Polyadic([[A2, TRIANGLE]]), Opium(3, 2))
    assert isinstance(Q, Polyadic)
    assert len(Q.cores) == 1 and len(Q.cores[0]) == 3
    assert isinstance(Q.cores[0][-1], Opium)
    assert (Q.cores[0][-1].dim, Q.cores[0][-1].coeff) == (3, 2)
    assert np.array_equal(poly_full(Q), np.kron(TWO_CORE, 2 * np.eye(3)))


def test_an_opium_on_the_left_is_prepended_to_the_core_list():
    """`kron(opium(3,2),Q)`, and the same object applied to a matrix."""

    Q = kron(Opium(3, 2), Polyadic([[A2, TRIANGLE]]))
    reference = np.kron(2 * np.eye(3), TWO_CORE)
    assert isinstance(Q, Polyadic)
    assert len(Q.cores) == 1 and len(Q.cores[0]) == 3
    assert isinstance(Q.cores[0][0], Opium)
    assert np.array_equal(poly_full(Q), reference)
    x = _cplx(12, 2)
    assert np.allclose(Q @ x, reference @ x, rtol=1e-12, atol=1e-12)


def test_a_one_core_polyadic_with_an_opium_keeps_both():
    """`kron(polyadic({{A2}}),opium(3,1))` has two cores, the second an opium."""

    Q = kron(Polyadic([[A2]]), Opium(3, 1))
    assert isinstance(Q, Polyadic)
    assert len(Q.cores[0]) == 2
    assert isinstance(Q.cores[0][1], Opium)
    assert np.array_equal(poly_full(Q), np.kron(A2, np.eye(3)))


def test_an_affixed_polyadic_with_an_opium_nests():
    """`kron(prefix(left,p),opium(2,3))` is one 10x12 term of a polyadic and an opium."""

    left = np.arange(1.0, 31.0).reshape(5, 6, order='F')
    core = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]])
    Q = kron(prefix(left, Polyadic([[A2, core]])), Opium(2, 3))
    assert isinstance(Q, Polyadic)
    assert Q.shape == (10, 12)
    assert isinstance(Q.cores[0][0], Polyadic) and isinstance(Q.cores[0][1], Opium)
    assert np.array_equal(poly_full(Q), np.kron(left @ np.kron(A2, core), 3 * np.eye(2)))


def test_an_opium_with_no_polyadic_has_the_value_of_the_opium_method():
    """`kron(opium(3,2),A2)` goes to the opium class in MATLAB, and is the same matrix here."""

    assert np.array_equal(poly_full(kron(Opium(3, 2), A2)), np.kron(2 * np.eye(3), A2))
    assert np.array_equal(poly_full(kron(A2, Opium(3, 2))), np.kron(A2, 2 * np.eye(3)))


@pytest.mark.parametrize('order', [1, 2])
def test_what_is_not_numeric_is_still_refused(order):
    """The grumble's message, for an operand that is neither a matrix nor a polyadic."""

    operands = (Polyadic([[A2]]), 'A') if order == 1 else ('A', Polyadic([[A2]]))
    with pytest.raises(ValueError, match='operands must be either matrices or polyadics'):
        kron(*operands)


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def _small():
    """The polyadic of one implicit core, which applies the 2x3 matrix A23."""
    return Polyadic([[_implicit()]])


def test_a_matrix_on_the_left_of_an_implicit_polyadic_keeps_the_metadata_aligned():
    """`kron(eye(2),small)`: MATLAB's cores are an opium and a function handle."""
    c = kron(np.eye(2), _small())

    assert isinstance(c.cores[0][0], Opium) and callable(c.cores[0][1])
    assert c.core_dims == [[None, [2, 3]]]
    assert c.core_adj[0][0] is None and callable(c.core_adj[0][1])
    rhs = np.arange(1.0, 13).reshape(6, 2, order='F')
    np.testing.assert_allclose(mtimes(c, rhs), np.kron(np.eye(2), A23) @ rhs, rtol=1e-14, atol=0)


def test_a_matrix_on_the_right_of_an_implicit_polyadic_keeps_the_metadata_aligned():
    """`kron(small,eye(2))`: a function handle and an opium."""
    c = kron(_small(), np.eye(2))

    assert callable(c.cores[0][0]) and isinstance(c.cores[0][1], Opium)
    assert c.core_dims == [[[2, 3], None]]
    assert callable(c.core_adj[0][0]) and c.core_adj[0][1] is None
    rhs = np.arange(1.0, 13).reshape(6, 2, order='F')
    np.testing.assert_allclose(mtimes(c, rhs), np.kron(A23, np.eye(2)) @ rhs, rtol=1e-14, atol=0)


def test_every_term_of_the_polyadic_gets_the_new_entry():
    """A two-term polyadic: both terms are extended, cores and metadata alike."""
    two_terms = Polyadic([[_implicit(), A2], [A2, _implicit()]])

    c = kron(two_terms, TRIANGLE)

    assert c.core_dims == [[[2, 3], None, None], [None, [2, 3], None]]
    assert [len(term) for term in c.core_adj] == [3, 3]
    rhs = np.arange(1.0, 25).reshape(12, 2, order='F')
    reference = np.kron(np.kron(A23, A2) + np.kron(A2, A23), TRIANGLE)
    np.testing.assert_allclose(mtimes(c, rhs), reference @ rhs, rtol=1e-13, atol=0)


def test_two_implicit_polyadics_nest_and_flatten():
    """`kron(small,small)`: two function handles in one term, 4x9, in MATLAB."""
    c = kron(_small(), _small())

    assert callable(c.cores[0][0]) and callable(c.cores[0][1])
    assert c.core_dims == [[[2, 3], [2, 3]]]
    assert c.shape == (4, 9)
    rhs = np.arange(1.0, 19).reshape(9, 2, order='F')
    np.testing.assert_allclose(mtimes(c, rhs), np.kron(A23, A23) @ rhs, rtol=1e-14, atol=0)


def test_an_implicit_polyadic_beside_a_matrix_polyadic():
    """`kron(small,polyadic({{B,B}}))`: MATLAB's cores are a function handle and two matrices, 8x12."""
    c = kron(_small(), Polyadic([[A2, A2]]))

    assert [callable(core) for core in c.cores[0]] == [True, False, False]
    assert c.core_dims == [[[2, 3], None, None]]
    assert c.shape == (8, 12)
    rhs = np.arange(1.0, 25).reshape(12, 2, order='F')
    np.testing.assert_allclose(mtimes(c, rhs), np.kron(A23, np.kron(A2, A2)) @ rhs, rtol=1e-13, atol=0)


def test_an_affixed_implicit_polyadic_nests_and_keeps_its_action():
    """`kron(prefix(eye(2),small),eye(2))`: the unit prefix goes, and MATLAB's cores are a handle and an opium."""
    c = kron(polyadic_prefix(np.eye(2), _small()), np.eye(2))

    assert callable(c.cores[0][0]) and isinstance(c.cores[0][1], Opium)
    assert c.core_dims == [[[2, 3], None]]
    rhs = np.arange(1.0, 13).reshape(6, 2, order='F')
    np.testing.assert_allclose(mtimes(c, rhs), np.kron(A23, np.eye(2)) @ rhs, rtol=1e-14, atol=0)


def test_the_callers_implicit_polyadic_is_left_as_it_was():
    """MATLAB passes by value: the operand keeps one core and one metadata entry."""
    small = _small()

    kron(small, np.eye(2))
    kron(np.eye(2), small)

    assert len(small.cores[0]) == 1 and small.core_dims == [[[2, 3]]] and len(small.core_adj[0]) == 1


def test_a_bare_description_is_not_an_operand():
    """An implicit core description is not numeric: it enters a polyadic through the constructor only."""
    with pytest.raises(ValueError, match='operands must be either matrices or polyadics'):
        kron(_implicit(), np.eye(2))
