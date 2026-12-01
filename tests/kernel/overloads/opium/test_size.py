"""Tests for kernel/overloads/opium/size.py, and for its fixed-arity shape.

`@opium/size.m`'s own header declares the output as *"answer - a vector with
one or two elements"*, and its `nargin==1` branch is `varargout{1}=[op.dim
op.dim]` -- one MATLAB row vector, not two outputs. `size` returns
`list[int] | int` -- **one** value on every path, because a list is one return
value -- as `polyadic/size.py`, `rcv/size.py` and `ttclass/size.py` do, and not
the `X | tuple[X, Y]` form that the fixed-arity return convention forbids. See
`DIV: b9cd6c70b93cd1ddef3396`.

Four things need proving and they are separate questions:

**The arity is one on every path.** Asserted directly on the returned object
rather than by unpacking, because unpacking is exactly what cannot tell a
2-tuple from a 2-list.

**The numbers are the `.m`'s.** Both the vector form and each scalar form are
pinned against `[op.dim op.dim]` and `op.dim`, which is all `@opium/size.m`
computes; there is no arithmetic here for a container change to perturb.

**The one landed call site reads.**
`src/spintropy/tests/kernel/test_dynamic_overload_sparse_polyadic_suite.py`
wraps the result in `np.array(..., dtype=float)`; that expression is
reproduced here so this file fails first if the container changes.

**The free function and the method agree.** `opium.py` carries a second copy
of this logic as `Opium.size`. Nothing makes the two stay in step except this
assertion.

`_grumble` carries both of `@opium/size.m`'s `dim` clauses, and
`test_grumble_rejects_a_non_scalar_dim` pins the first, the non-scalar one.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import Opium
from spintropy.kernel.overloads.opium.size import size

# @opium/size.m computes nothing: the answer is op.dim, twice
DIM = 3


@pytest.fixture
def op():
    """A scaled OPIUM -- the coefficient must not reach the answer."""
    return Opium(DIM, 2)


def test_vector_form_is_a_list_of_two(op):
    """`size(op)` is [op.dim, op.dim], as a list."""
    answer = size(op)
    assert isinstance(answer, list)
    assert answer == [DIM, DIM]


def test_vector_form_holds_python_ints(op):
    """Not np.int64: Opium stores `int(dim)` and nothing widens it."""
    answer = size(op)
    assert [type(x) for x in answer] == [int, int]


@pytest.mark.parametrize('dim', [0, 1])
def test_scalar_form_is_a_bare_int(op, dim):
    """A square matrix, so both selectors give the same number."""
    answer = size(op, dim)
    assert isinstance(answer, int)
    assert answer == DIM


def test_arity_is_one_on_every_path(op):
    """Fixed arity, counted on the returned object, never by unpacking -- a
    2-tuple and a 2-list unpack identically, so unpacking cannot tell them apart."""
    for call in (lambda: size(op), lambda: size(op, 0), lambda: size(op, 1)):
        answer = call()
        assert not isinstance(answer, tuple)


def test_container_matches_the_three_siblings(op):
    """`polyadic/size.py`, `rcv/size.py` and `ttclass/size.py` all return a
    list for `dim=None` and a bare int for a valid `dim`, and so must this one.

    Asserted on what each function *returns*, never on
    `__annotations__['return']`: `from __future__ import annotations` leaves
    those as the raw source text, so comparing them across modules pins the
    spelling of three other files' unions rather than their behaviour and
    fails on a cosmetic reordering.
    """
    import scipy.sparse as sps

    from spintropy import Polyadic, Rcv, TtClass
    from spintropy.kernel.overloads.polyadic.size import size as poly_size
    from spintropy.kernel.overloads.rcv.size import size as rcv_size
    from spintropy.kernel.overloads.ttclass.size import size as tt_size

    siblings = (
        (poly_size, Polyadic([[np.eye(DIM)]])),
        (rcv_size, Rcv(sps.eye(DIM, format='csr'))),
        (tt_size, TtClass([1.0], [[np.eye(DIM)]], [0.0])),
    )
    for sibling, obj in siblings:
        assert type(sibling(obj)) is type(size(op)) is list
        assert type(sibling(obj, 0)) is type(size(op, 0)) is int
        assert type(sibling(obj, 1)) is type(size(op, 1)) is int


def test_the_landed_call_site_still_reads(op):
    """The exact expression at
    `src/spintropy/tests/kernel/test_dynamic_overload_sparse_polyadic_suite.py`,
    which is the only call site of this function under `src/spintropy/`."""
    np.testing.assert_array_equal(
        np.array(size(op), dtype=float),
        np.array([3.0, 3.0]),
    )


def test_the_vector_form_still_unpacks(op):
    """A list unpacks as a tuple does, so a caller that writes
    `m, n = size(op)` works.

    The `isinstance` is what narrows `list[int] | int` for mypy, and it is the
    honest form: the unpack is valid on the no-dim path and nowhere else, so
    the test says which path it is exercising instead of asserting it silently.
    """
    answer = size(op)
    assert isinstance(answer, list)
    m, n = answer
    assert (m, n) == (DIM, DIM)


def test_method_and_free_function_agree(op):
    """`Opium.size` is a second copy of this logic in `opium.py`, and nothing
    but this test keeps the two in step."""
    assert op.size() == size(op)
    assert op.size(0) == size(op, 0)
    assert op.size(1) == size(op, 1)
    assert type(op.size()) is type(size(op))


def test_shape_is_the_tuple_accessor(op):
    """`Opium.shape` is the fixed-arity accessor for a caller that wants a
    genuine tuple; `size` deliberately does not provide one."""
    assert op.shape == (DIM, DIM)
    assert isinstance(op.shape, tuple)
    assert list(op.shape) == size(op)


@pytest.mark.parametrize('dim', [2, 3, -1])
def test_grumble_rejects_a_dim_outside_zero_and_one(op, dim):
    """`@opium/size.m`'s `ismember(dim,[1 2])`, rebased to (0, 1) here.
    `DIV: c1d48e269bd5cbc88824ee`. MATLAB's dim=1 is dim=0."""
    with pytest.raises(ValueError, match='dim must be 0 or 1'):
        size(op, dim)


@pytest.mark.parametrize('dim', [np.array([0]), np.array([0, 1]), [0, 1], (0,)])
def test_grumble_rejects_a_non_scalar_dim(op, dim):
    """`@opium/size.m`'s `dim` check is a **two**-clause test,
    `(~isscalar(dim))||(~ismember(dim,[1 2]))`. With the second clause alone,
    `np.array([0])` answers 3 and `np.array([0, 1])` raises numpy's
    ambiguous-truth-value error instead of this message. The clause order is
    the `.m`'s own, and it has to be: `dim not in (0, 1)` is what raises on a
    multi-element array."""
    with pytest.raises(ValueError, match='dim must be 0 or 1'):
        size(op, dim)


def test_grumble_message_names_the_opium_class(op):
    """`@opium/size.m`'s message says "for a polyadic object" inside the
    opium file -- a copy-paste in the `.m`. `size` names opium.
    `DIV: 873ba5fb0dbc6c4a16faab`."""
    with pytest.raises(ValueError, match='for an opium object'):
        size(op, 7)


def test_a_non_opium_first_argument_is_rejected():
    """MATLAB reaches this function only by class dispatch; Python has to
    check."""
    with pytest.raises(ValueError, match='must be an Opium object'):
        size(np.eye(DIM))


def test_the_coefficient_never_reaches_the_answer():
    """`@opium/size.m` reads `op.dim` and never `op.coeff`."""
    assert size(Opium(DIM, 1)) == size(Opium(DIM, -4.5)) == [DIM, DIM]
