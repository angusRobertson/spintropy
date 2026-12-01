"""Tests for kernel/overloads/ttclass/subsref.py, pinning its index grumble.

Spinach's reason: *"Scalar indices were passed to ttclass_ind2sub without any
range check, and the mixed-radix conversion wraps out-of-range values, so
tt(j,k) with an index beyond the matrix dimension silently returned an element
from an unrelated position instead of raising an indexing error."*

The `grumble(row_ind,col_ind,siz)` rejects non-numeric, non-real,
non-integer (`mod(row_ind,1)~=0`), `<1` and `>flintmax` subscripts, and then
runs a mixed-radix bounds test that divides `row_ind-1` down through the mode
sizes and errors if anything is left over.

**Python indices are 0-based, so the rebasing is the work, not the
transcription.** `row_ind<1` becomes `row_idx<0` and `leftover=row_ind-1`
becomes `leftover=row_idx`. The consequence worth stating loudly is that a
NEGATIVE subscript is an error. Without the grumble it would wrap -- and wrap
*correctly*, because mixed-radix decomposition under Python's floor-division
and modulo reproduces Python's own negative-index semantics, so `tt[-1, -1]`
would return the true last element. Raising is the faithful reading of the
`.m`'s lower bound.

The `>flintmax` clause has no counterpart: Python integers have arbitrary
precision, which is the standing convention for `size.py`'s `intmax` guard too.
The `.m`'s error strings are kept byte for byte regardless.

Every valid element is checked against a dense reference first, because a
grumble that rejected everything would pass all the negative tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.subsref import subsref

A = np.arange(4.0).reshape(2, 2)
B = np.arange(4.0, 8.0).reshape(2, 2)

ROW_TYPE_MSG = 'row index must be a positive integer not exceeding flintmax.'
COL_TYPE_MSG = 'column index must be a positive integer not exceeding flintmax.'
ROW_RANGE_MSG = 'row index must be a positive integer within matrix dimensions.'
COL_RANGE_MSG = 'column index must be a positive integer within matrix dimensions.'


@pytest.fixture
def train():
    """A two-core train representing the 4x4 matrix kron(A, B)."""
    return TtClass(1.0, [[A], [B]], 0.0)


@pytest.fixture
def dense():
    """The matrix the train represents."""
    return np.kron(A, B)


def test_every_valid_element_still_reads(train, dense):
    """The grumble must not have narrowed the accepted range."""
    for i in range(4):
        for j in range(4):
            assert subsref(train, (i, j)) == pytest.approx(dense[i, j])


def test_an_out_of_range_row_now_raises_instead_of_wrapping(train):
    """The defect Spinach names: without the bounds test, index 4 of a 4-row matrix returns row 0."""
    with pytest.raises(ValueError, match=ROW_RANGE_MSG):
        subsref(train, (4, 0))


def test_an_out_of_range_column_now_raises_instead_of_wrapping(train):
    """The same mixed-radix wrap, on `siz(:,2)`."""
    with pytest.raises(ValueError, match=COL_RANGE_MSG):
        subsref(train, (0, 4))


@pytest.mark.parametrize('row', [4, 5, 16, 100])
def test_the_bounds_test_is_the_mixed_radix_leftover(train, row):
    """`leftover=row_idx; for n, leftover=floor(leftover/siz(n,1)); if leftover>0`."""
    with pytest.raises(ValueError, match=ROW_RANGE_MSG):
        subsref(train, (row, 0))


@pytest.mark.parametrize('bad', [2.7, -0.5, float('nan'), float('inf')])
def test_a_non_integer_row_is_refused(train, bad):
    """`mod(row_ind,1)~=0` -- without it 2.7 would be truncated to 2 silently."""
    with pytest.raises(ValueError, match=ROW_TYPE_MSG):
        subsref(train, (bad, 0))


@pytest.mark.parametrize('bad', [2.7, -0.5, float('nan')])
def test_a_non_integer_column_is_refused(train, bad):
    """The same clause on the column subscript."""
    with pytest.raises(ValueError, match=COL_TYPE_MSG):
        subsref(train, (0, bad))


def test_a_whole_float_subscript_is_still_accepted(train, dense):
    """`mod(2.0,1)==0`, so MATLAB accepts it and so must subsref()."""
    assert subsref(train, (2.0, 3.0)) == pytest.approx(dense[2, 3])


@pytest.mark.parametrize('bad', [1j, 2 + 0j])
def test_a_complex_row_is_refused(train, bad):
    """`~isreal(row_ind)`, read as a property of the TYPE and not of the value.

    That is the same reading `rcv.py`'s `_is_real` already takes in this tree, so
    a zero-imaginary `complex` such as `2+0j` is refused rather than narrowed.
    """
    with pytest.raises(ValueError, match=ROW_TYPE_MSG):
        subsref(train, (bad, 0))


def test_a_non_numeric_row_is_refused(train):
    """`~isnumeric(row_ind)`."""
    with pytest.raises(ValueError, match=ROW_TYPE_MSG):
        subsref(train, ('a', 0))


@pytest.mark.parametrize('row', [-1, -2, -4])
def test_a_negative_row_is_now_refused(train, row):
    """The 0-based rebasing of `row_ind<1`.

    Without the grumble these would return the correct element by Python's own
    negative-index convention; Spinach has no such convention and rejects the
    whole range below the first element.
    """
    with pytest.raises(ValueError, match=ROW_TYPE_MSG):
        subsref(train, (row, 0))


@pytest.mark.parametrize('col', [-1, -3])
def test_a_negative_column_is_now_refused(train, col):
    """The same rebasing on the column subscript."""
    with pytest.raises(ValueError, match=COL_TYPE_MSG):
        subsref(train, (0, col))


def test_the_row_subscript_is_checked_before_the_column(train):
    """The `.m` grumbles the row first; swapping the blocks changes the message."""
    with pytest.raises(ValueError, match=ROW_TYPE_MSG):
        subsref(train, (-1, -1))


@pytest.mark.parametrize('yes', [True, np.True_])
def test_a_bool_subscript_is_accepted_as_one(train, dense, yes):
    """The `.m`'s `islogical -> double` conversion, mirrored as a type in the accepted list.

    Python's `bool` is an `int` subclass and would pass without help; `np.bool_`
    is not, so both are named. MATLAB's `true` is the subscript 1 and selects the
    FIRST element; under the 0-based convention `True` is 1 and selects the
    second. That is a consequence of the rebasing.
    """
    assert subsref(train, (yes, yes)) == pytest.approx(dense[1, 1])


def test_the_arity_and_advanced_indexing_guards_are_unchanged(train):
    """The arity and advanced-indexing checks, pinned so the grumble does not displace them."""
    with pytest.raises(ValueError, match='exactly two indices required'):
        subsref(train, (0,))
    with pytest.raises(ValueError, match='advanced indexing is not implemented'):
        subsref(train, (np.array([0, 1]), 0))


def test_the_dunder_route_grumbles_too(train, dense):
    """`TtClass.__getitem__` delegates here, so `tt[i, j]` gets the same guard."""
    assert train[2, 3] == pytest.approx(dense[2, 3])
    with pytest.raises(ValueError, match=ROW_RANGE_MSG):
        train[9, 0]
