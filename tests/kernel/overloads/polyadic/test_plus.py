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
    c=single(2)+P;  class(c), numel(c.cores)                       ->  polyadic 2
    c=int64(0)+P;   class(c), numel(c.cores)                       ->  polyadic 1
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full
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


@pytest.mark.parametrize('scalar', NUMPY_SCALARS, ids=lambda s: type(s).__name__)
def test_polyadic_plus_numpy_scalar_appends_a_scalar_term(scalar):
    """A NumPy scalar is `isscalar` to the grumble, counts one non-zero in the
    shortcuts, and becomes a sum term in the two matrix branches.

    MATLAB R2026a gives two cores for `P+single(2)` and `single(2)+P`.
    """
    right = plus(Polyadic([[A2, B2]]), scalar)
    left = plus(scalar, Polyadic([[A2, B2]]))

    for c in (right, left):
        assert isinstance(c, Polyadic)
        assert len(c.cores) == 2
        np.testing.assert_allclose(full(c), np.kron(A2, B2) + complex(scalar), rtol=0, atol=1e-14)


@pytest.mark.parametrize('zero', [np.int64(0), np.float32(0.0), np.complex64(0.0)], ids=lambda s: type(s).__name__)
def test_a_zero_numpy_scalar_takes_the_shortcut(zero):
    """`nnz(int64(0))` is 0, so MATLAB returns `simplify(P)`: one term, measured."""
    c = plus(Polyadic([[A2, B2]]), zero)

    assert isinstance(c, Polyadic)
    assert len(c.cores) == 1
    np.testing.assert_allclose(full(c), np.kron(A2, B2), rtol=0, atol=1e-14)
