"""Tests for kernel/overloads/rcv/times.py, pinning its operand-order symmetry.

`C=times(A,B)` takes the RCV matrix on either side, in a two-way branch, and the
grumble's first clause is *"exactly one of the arguments must be an RCV sparse
matrix."*. Spinach's reason:

    The elementwise product was implemented as times(k,A) with the grumbler
    requiring the second argument to be RCV, so scalar.*rcv worked while
    rcv.*scalar failed validation. Both orders are now dispatched, matching
    rcv/mtimes, and the grumbler additionally refuses two RCV operands, which
    previously slipped through because RCV overloads isnumeric to true.

That last sentence is a refusal as well as a symmetry, and it is the half that
is easy to miss. `@rcv/rcv.m` overloads `isnumeric` to true, so a grumble that
asked only `isnumeric` would accept a 1x1 `Rcv` as the multiplier; the `xor`
clause refuses two RCV operands outright.

Sibling `@rcv/rdivide.m` keeps its mirror-image restriction, which is pinned
here so the two are not later "harmonised".

Note that no Python operator routes here: `rcv.py` binds `__mul__`/`__rmul__` to
`mtimes`, which has always handled a scalar in either position, so `times` is
reachable by explicit import only. The products are pinned against `mtimes` for
exactly that reason -- the two must not disagree.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.mtimes import mtimes
from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.rdivide import rdivide
from spintropy.kernel.overloads.rcv.times import times

MATRIX = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])

XOR_MSG = 'exactly one of the arguments must be an RCV sparse matrix.'
SCALAR_MSG = 'multiplication is only defined by numeric scalars.'


@pytest.fixture
def r():
    """An RCV sparse matrix with three stored values."""
    return Rcv(sps.csr_matrix(MATRIX))


@pytest.mark.parametrize('k', [3, -2.5, 0, 1j, 2 - 3j])
def test_both_operand_orders_are_accepted(r, k):
    """`if isa(A,'rcv'), A.val=A.val*B; else B.val=B.val*A; end`."""
    assert np.allclose(times(r, k).val, times(k, r).val)


@pytest.mark.parametrize('k', [3, -2.5, 1j])
def test_the_scalar_first_order_still_works(r, k):
    """The scalar-first order, which both call sites use."""
    assert np.allclose(times(k, r).val, k * r.val)


@pytest.mark.parametrize('k', [3, -2.5, 1j])
def test_the_rcv_first_order_is_the_new_capability(r, k):
    """The mutation pin: a grumble that required the RCV matrix second refuses `times(r, k)`."""
    assert np.allclose(times(r, k).val, r.val * k)


@pytest.mark.parametrize('k', [3, -2.5, 1j])
def test_the_product_agrees_with_mtimes(r, k):
    """`.* ` and `*` compute the same thing for a scalar; nothing may make them differ."""
    for out in (times(k, r), times(r, k)):
        assert np.allclose(out.sparse().toarray(), mtimes(k, r).sparse().toarray())


def test_the_represented_matrix_is_scaled(r):
    """End to end rather than through `val`, in both orders."""
    for out in (times(-4, r), times(r, -4)):
        assert np.allclose(out.sparse().toarray(), -4 * MATRIX)


def test_neither_argument_is_mutated(r):
    """MATLAB's rcv is a value class; times() copies explicitly. `KEEP: 63c0608c6ffe6fb0370f1c`."""
    before = r.val.copy()
    times(3, r)
    times(r, 3)
    assert np.array_equal(r.val, before)


def test_the_structure_survives_multiplication(r):
    """Only `val` changes -- not `row`, `col`, `num_rows` or `num_cols`."""
    out = times(r, 5)
    assert np.array_equal(out.row, r.row)
    assert np.array_equal(out.col, r.col)
    assert (out.num_rows, out.num_cols) == (r.num_rows, r.num_cols)


def test_a_zero_scalar_leaves_the_stored_zeroes_in_place(r):
    """RCV has no eliminate_zeros step and does not want one."""
    out = times(0, r)
    assert out.val.size == r.val.size
    assert np.allclose(out.val, 0.0)


def test_two_rcv_arguments_are_now_refused(r):
    """`~xor(isa(A,'rcv'),isa(B,'rcv'))`: two RCV operands are refused, at either size.

    `@rcv/rcv.m` overloads `isnumeric` to true, so a 1x1 Rcv would pass a grumble
    that asked only `isnumeric`.
    """
    one_by_one = Rcv(sps.csr_matrix(np.array([[7.0]])))
    for args in ((r, r), (r, one_by_one), (one_by_one, r), (one_by_one, one_by_one)):
        with pytest.raises(ValueError, match=XOR_MSG):
            times(*args)


def test_no_rcv_argument_is_refused():
    """The other side of the xor: two scalars are not a `.*` on an RCV either."""
    with pytest.raises(ValueError, match=XOR_MSG):
        times(3, 4)


@pytest.mark.parametrize('bad', [np.ones((2, 2)), np.array([1.0, 2.0]), sps.csr_matrix(MATRIX)])
def test_a_non_scalar_multiplier_is_refused(r, bad):
    """`(~isnumeric(scalar_arg))||(~isscalar(scalar_arg))`, in either position."""
    with pytest.raises(ValueError, match=SCALAR_MSG):
        times(r, bad)
    with pytest.raises(ValueError, match=SCALAR_MSG):
        times(bad, r)


def test_a_non_numeric_multiplier_is_refused(r):
    """MATLAB `isnumeric` is false for a logical and for a string."""
    for bad in (True, 'three'):
        with pytest.raises(ValueError, match=SCALAR_MSG):
            times(r, bad)


@pytest.mark.parametrize('k', [np.array([[2.0]]), sps.csr_matrix(np.array([[2.0]])), np.float64(2.0)])
def test_a_one_by_one_container_is_still_a_scalar(r, k):
    """`isscalar` accepts a 1x1 array, and `_scalar_value` reads the number out of it."""
    for out in (times(k, r), times(r, k)):
        assert out.val.shape == r.val.shape
        assert np.allclose(out.val, 2.0 * r.val)


def test_rdivide_keeps_its_mirror_image_restriction(r):
    """`@rcv/rdivide.m` keeps its restriction; `k./A` must fail."""
    assert np.allclose(rdivide(r, 2).val, r.val / 2)
    with pytest.raises(ValueError):
        rdivide(2, r)
