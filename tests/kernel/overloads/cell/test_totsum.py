"""Tests for kernel/overloads/cell/totsum.py, pinning the all-sparse gate.

The gate is `sparse_path=all(r_u_sparse(:));`, which makes the code agree with
the header it carries -- *"Notes: if all elements of A are sparse, a sparse
result will be returned"* -- where an `any` gate would contradict it.

Two things are pinned:

**Which branch runs.** A mixed dense/sparse list takes the FULL path and
returns a dense result, not the COO-triplet path's `csr_matrix`. The summed
numbers agree either way; the storage class of the result does not, and an
all-sparse list cannot tell the two gates apart, because there `any` and `all`
agree.

**What the dense accumulator is.** MATLAB's dense branch opens
`S=zeros(size(A{1}),class(A{1}))`, so the accumulator carries the class of the
first element. totsum's is `np.zeros(a[0].shape, dtype=a[0].dtype)`, whose two
halves have two different reasons. `dtype=` carries the class. The explicit
`.shape` must stay: `np.zeros_like(a[0])` is the same thing for an ndarray and
is NOT the same thing for a scipy sparse matrix -- it returns a 0-d object
array -- and under `all` that line is reachable whenever the list holds at
least one dense element, so `a[0]` may then be sparse.

DTYPE is the observable that separates the accumulator spellings; shape is not.
The 0-d object array `np.zeros_like` returns for a csr adds as an identity, so
it gives the same container, the same shape and the same numbers on every mixed
float list. An INTEGER `a[0]` is what discriminates: a bare
`np.zeros(a[0].shape)` is float64, like MATLAB's bare `zeros`, and promotes an
integer sum to float64; with `dtype=` the integer class survives. Spinach's
probe for the `.m` reads `S=[6 8;10 12], class=int32`, and totsum returns
`[[6, 8], [10, 12]]` at int64 for the same input -- the class preserved, at
numpy's integer width rather than MATLAB's. That is the mutation pin below,
and it is the only assertion in this file that can fail if the accumulator
line is reverted.

The dense result of a MIXED list is a `numpy.matrix`, because `ndarray + spmatrix`
dispatches through scipy. It is dense and it holds MATLAB's numbers, and the
container is recorded rather than worked around here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.totsum import totsum

DENSE_A = np.array([[1.0, 2.0], [3.0, 4.0]])
DENSE_B = np.array([[10.0, 20.0], [30.0, 40.0]])
SPARSE_A = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]]))
SPARSE_B = sps.csr_matrix(np.array([[0.0, 3.0], [4.0, 0.0]]))

# The integer counterparts, which are what separates the two accumulator spellings
INT_DENSE_A = np.array([[1, 2], [3, 4]])
INT_DENSE_B = np.array([[5, 6], [7, 8]])
INT_SPARSE_A = sps.csr_matrix(np.array([[1, 0], [0, 2]]))


def _dense(x):
    """The elements of a result, whatever container it arrived in."""
    return np.asarray(x.toarray() if sps.issparse(x) else x)


def test_an_all_sparse_list_still_takes_the_sparse_path():
    """An all-sparse list, on which an `any` gate and the `all` gate agree."""
    out = totsum([SPARSE_A, SPARSE_B])
    assert sps.issparse(out)
    assert np.allclose(_dense(out), _dense(SPARSE_A) + _dense(SPARSE_B))


def test_a_single_sparse_element_is_all_sparse():
    """`all` over a one-element list is the element itself."""
    out = totsum([SPARSE_A])
    assert sps.issparse(out)
    assert np.allclose(_dense(out), _dense(SPARSE_A))


def test_an_all_dense_list_still_takes_the_full_path():
    """An all-dense list takes the full path under either gate, and the dense accumulator sums it."""
    out = totsum([DENSE_A, DENSE_B])
    assert not sps.issparse(out)
    assert np.allclose(_dense(out), DENSE_A + DENSE_B)


@pytest.mark.parametrize(
    'cells',
    [
        [SPARSE_A, DENSE_A],
        [DENSE_A, SPARSE_A],
        [SPARSE_A, SPARSE_B, DENSE_A],
        [DENSE_A, SPARSE_A, SPARSE_B],
    ],
)
def test_a_mixed_list_now_returns_a_dense_result(cells):
    """The mutation pin: an `any` gate returns a `csr_matrix` for all of these."""
    out = totsum(cells)
    assert not sps.issparse(out)


@pytest.mark.parametrize(
    'cells',
    [
        [SPARSE_A, DENSE_A],
        [DENSE_A, SPARSE_A],
        [SPARSE_A, SPARSE_B, DENSE_A],
    ],
)
def test_the_summed_values_are_unaffected_by_which_branch_runs(cells):
    """Only the storage class moved; the arithmetic must be identical either way."""
    expected = sum(_dense(c) for c in cells)
    assert np.allclose(_dense(totsum(cells)), expected)


def test_the_dense_accumulator_has_the_shape_of_the_first_element():
    """`zeros(size(A{1}),...)` -- reachable with a sparse `A{1}` only under `all`.

    A reachability assertion, NOT a mutation pin, and it says so because it read
    as one: `np.zeros_like(wide_sparse)` is a 0-d object array that adds as an
    identity, so the `np.zeros_like` spelling gives the same container, the same
    (2, 3) shape and the same numbers here. The pin is the dtype test below.
    """
    wide_sparse = sps.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]))
    wide_dense = np.ones((2, 3))
    out = totsum([wide_sparse, wide_dense])
    assert _dense(out).shape == (2, 3)
    assert np.allclose(_dense(out), _dense(wide_sparse) + wide_dense)


@pytest.mark.parametrize(
    'cells',
    [
        [INT_DENSE_A, INT_DENSE_B],
        [INT_SPARSE_A, INT_DENSE_A],
        [INT_DENSE_A, INT_SPARSE_A],
    ],
)
def test_the_dense_accumulator_preserves_the_class_of_the_first_element(cells):
    """The mutation pin for `S=zeros(size(A{1}),class(A{1}))`, on the discriminating input.

    Every parametrisation here has an integer `a[0]`, so the accumulator is
    integer and the sum stays integer. Drop the `dtype=` and the accumulator is
    float64, as MATLAB's bare `zeros` is, and all three of these read `float64`
    instead.

    The class is asserted against `a[0]` rather than against a literal, because
    what is pinned is the preservation and not any particular width:
    MATLAB's probe returns int32 for its int32 input where numpy's default
    integer here is int64.
    """
    out = totsum(cells)
    assert np.asarray(out).dtype == cells[0].dtype
    assert np.allclose(np.asarray(out), sum(_dense(c) for c in cells))


def test_a_float_list_cannot_tell_the_two_accumulator_spellings_apart():
    """The negative control for the pin above, so its narrowness is on the record."""
    assert totsum([DENSE_A, DENSE_B]).dtype == np.float64
    assert np.asarray(totsum([SPARSE_A, DENSE_A])).dtype == np.float64


def test_grumble_rejects_a_non_numeric_element():
    """`all elements of A must be numeric.`"""
    with pytest.raises(ValueError, match='all elements of A must be numeric.'):
        totsum([DENSE_A, 'not a matrix'])
