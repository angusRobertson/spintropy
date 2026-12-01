"""Tests for kernel/overloads/rcv/plus.py, pinning its scalar-refusal guard.

Both refusal branches carry an `~isa(...,'rcv')` clause:

    if isa(A,'rcv')&&(~isa(B,'rcv'))&&isscalar(B)&&isnumeric(B)
    elseif isa(B,'rcv')&&(~isa(A,'rcv'))&&isscalar(A)&&isnumeric(A)

Spinach's reason: `@rcv` overloads `isnumeric` to return true and `isscalar` is
size-based through the overloaded `size`, so without the clause two genuine 1x1
RCV matrices would be misrouted into the scalar refusal instead of the RCV+RCV
branch.

The guard itself is shadowed. `plus.py` takes `_is_numeric` from `rcv.py`,
which answers False for an `Rcv` object where MATLAB's overloaded `isnumeric`
answers true, so the refusal branches skip two RCV operands without the clause.
The 1x1 tests below therefore pin the behaviour through the predicates `plus.py`
uses. The guard is pinned separately, by making `_is_numeric` answer as MATLAB's
overload does and checking that two 1x1 RCV matrices still add.

The refusals are pinned too: a numeric scalar on either side is
refused, and so is a 1x1 scipy sparse operand, because it is not an RCV object
and branch 1 tests `isscalar` before branch 4 tests `issparse`.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.plus import plus
from spintropy import Rcv
from spintropy.kernel.overloads.rcv.rcv import _is_numeric

PLUS_MODULE = importlib.import_module('spintropy.kernel.overloads.rcv.plus')

MATRIX_A = np.array([[1.0, 0.0, 2.0], [0.0, -3.0, 0.0]])
MATRIX_B = np.array([[0.0, 4.0, 1.0], [5.0, 0.0, 0.0]])

SCALAR_MSG = 'adding a scalar makes a matrix non-sparse; inflate manually first.'
SIZE_MSG = 'matrix sizes must match.'


def _one_by_one(value):
    """An RCV sparse matrix representing the 1x1 matrix [value]."""
    return Rcv(sps.csr_matrix(np.array([[value]])))


def _matlab_is_numeric(obj):
    """MATLAB isnumeric as `@rcv` overloads it: true for an RCV object, the array predicate otherwise."""
    if isinstance(obj, Rcv):
        return True
    return _is_numeric(obj)


def test_two_one_by_one_rcv_matrices_add():
    """Two 1x1 RCV matrices take the RCV+RCV branch, not the scalar refusal."""
    out = plus(_one_by_one(3.0), _one_by_one(5.0))
    assert isinstance(out, Rcv)
    assert (out.num_rows, out.num_cols) == (1, 1)
    assert np.array_equal(out.full(), np.array([[8.0]]))


def test_the_guard_routes_two_one_by_one_rcv_matrices_under_matlab_predicates(monkeypatch):
    """The guard pin: with `isnumeric` true for an RCV object, only the guard avoids the refusal."""
    monkeypatch.setattr(PLUS_MODULE, '_is_numeric', _matlab_is_numeric)
    assert PLUS_MODULE._is_numeric(_one_by_one(3.0)) is True
    assert PLUS_MODULE._is_scalar(_one_by_one(3.0)) is True
    out = plus(_one_by_one(3.0), _one_by_one(5.0))
    assert np.array_equal(out.full(), np.array([[8.0]]))
    big = Rcv(sps.csr_matrix(MATRIX_A))
    small = _one_by_one(7.0)
    for args in ((big, small), (small, big)):
        with pytest.raises(ValueError, match=SIZE_MSG):
            plus(*args)


def test_two_one_by_one_rcv_matrices_add_through_the_operator():
    """`Rcv.__add__` and `Rcv.__radd__` route to `plus`, so `+` is fixed as well."""
    ra = _one_by_one(3.0)
    rb = _one_by_one(5.0)
    assert np.array_equal((ra + rb).full(), np.array([[8.0]]))
    assert np.array_equal((rb + ra).full(), np.array([[8.0]]))


def test_one_by_one_addition_concatenates_storage():
    """The 1x1 case takes the RCV addition branch, which concatenates without summing."""
    out = plus(_one_by_one(3.0), _one_by_one(5.0))
    assert np.array_equal(out.val, np.array([3.0, 5.0]))
    assert np.array_equal(out.row, np.array([0, 0]))
    assert np.array_equal(out.col, np.array([0, 0]))


def test_larger_rcv_addition_is_unaffected():
    """`full(ra+rb)` equals `full(A+B)`, as Spinach's arithmetic suite checks."""
    out = plus(Rcv(sps.csr_matrix(MATRIX_A)), Rcv(sps.csr_matrix(MATRIX_B)))
    assert np.array_equal(out.full(), MATRIX_A + MATRIX_B)


def test_one_by_one_rcv_against_a_larger_rcv_reports_the_size_mismatch():
    """The 1x1 operand reaches the size check, not the scalar refusal."""
    big = Rcv(sps.csr_matrix(MATRIX_A))
    small = _one_by_one(7.0)
    for args in ((big, small), (small, big)):
        with pytest.raises(ValueError, match=SIZE_MSG):
            plus(*args)


def test_operands_are_not_mutated():
    """MATLAB's rcv is a value class; plus() copies explicitly. `KEEP: 63c0608c6ffe6fb0370f1c`."""
    ra = _one_by_one(3.0)
    rb = _one_by_one(5.0)
    plus(ra, rb)
    assert np.array_equal(ra.val, np.array([3.0]))
    assert np.array_equal(rb.val, np.array([5.0]))


@pytest.mark.parametrize('scalar', [2, -1.5, 1j, np.float64(2.0), np.array([[2.0]])])
def test_a_numeric_scalar_is_still_refused_on_either_side(scalar):
    """The guard excludes only RCV objects; a genuine numeric scalar still takes the refusal."""
    for r in (_one_by_one(3.0), Rcv(sps.csr_matrix(MATRIX_A))):
        with pytest.raises(ValueError, match=SCALAR_MSG):
            plus(r, scalar)
        with pytest.raises(ValueError, match=SCALAR_MSG):
            plus(scalar, r)


def test_a_one_by_one_sparse_operand_is_still_refused():
    """A 1x1 sparse matrix is not an RCV object, so branch 1 or 2 still fires before 4 or 5."""
    ra = _one_by_one(3.0)
    one_by_one_sparse = sps.csr_matrix(np.array([[5.0]]))
    with pytest.raises(ValueError, match=SCALAR_MSG):
        plus(ra, one_by_one_sparse)
    with pytest.raises(ValueError, match=SCALAR_MSG):
        plus(one_by_one_sparse, ra)
