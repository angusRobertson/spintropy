"""Tests for kernel/overloads/ttclass/numel.py.

`numel.m` forms an exact int64 product of the sizes, refuses a count above
`flintmax`, and returns a `double`. An unqualified `intmax` bound would be
`intmax('int32')`, and would refuse every train above ~2.1e9 elements.

`sizes()` is int64, so `int(np.prod(sizes(tt)))` would bring a count of 2^64
back as 0 and a count of 2^63 as -2^63, silently. `numel` forms the product in
Python integers, which are exact, refuses anything above 2^53 with Spinach's
message, and returns a float as MATLAB returns a double. MATLAB R2026a was run
on the flintmax boundary and on the probe counts below.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.numel import numel
from spintropy.kernel.overloads.ttclass.sizes import sizes

FLINTMAX_MSG = "the number of elements exceeds Matlab's flintmax."


def _train(shapes: list[tuple[int, int]]) -> TtClass:
    """A one-term train whose cores have the given (rows, columns)."""
    return TtClass(1.0, [[np.ones(shape)] for shape in shapes], 0.0)


def test_a_small_count_is_a_double():
    """Both mode sizes of every core count, and the answer is a float, as MATLAB's is a double.

    Catches: returning an int, and a product over the
    row sizes only (which gives 8).
    """
    T = _train([(2, 3), (4, 5)])
    n = numel(T)
    assert type(n) is float
    assert n == 120.0
    assert n == T.full().size


def test_exactly_flintmax_is_accepted():
    """26 cores of 2x2 and one of 2x1 is 2^53, the largest count MATLAB accepts (measured).

    Catches: `>=` for `>`, and an int32 `intmax` bound.
    """
    n = numel(_train([(2, 2)] * 26 + [(2, 1)]))
    assert n == 9007199254740992.0


def test_above_flintmax_is_refused():
    """27 cores of 2x2 is 2^54; MATLAB R2026a raises this message on it (measured).

    Catches: no guard.
    """
    with pytest.raises(ValueError, match=re.escape(FLINTMAX_MSG)):
        numel(_train([(2, 2)] * 27))


@pytest.mark.parametrize(
    'shapes',
    [[(2, 2)] * 32, [(2, 2)] * 31 + [(2, 1)]],
    ids=['2^64-wraps-to-zero', '2^63-wraps-negative'],
)
def test_an_int64_wraparound_is_not_silent(shapes):
    """Counts that int64 wraps to 0 and to -2^63 must still be refused.

    The first assertion checks the input really does wrap in numpy, so the test
    cannot pass by accident. Catches: `np.prod(sizes(tt))` with the guard in
    place, which returns 0.0 and a negative number and never raises.
    """
    T = _train(shapes)
    assert int(np.prod(sizes(T))) <= 0
    with pytest.raises(ValueError, match=re.escape(FLINTMAX_MSG)):
        numel(T)


def test_one_above_flintmax_is_refused():
    """2^53+1 = 321 * 28059810762433 rounds to 2^53 in floating point, and must still be refused.

    MATLAB's `int64(2^53)+1 > flintmax` is true (measured on R2026a), so the
    .m raises here. The second core is a zero-stride view assigned past the
    constructor: `sizes()` reads only the shape, and no memory is spent.
    Catches: `np.prod(sizes(tt), dtype=float)` with the guard in place, which
    returns 2^53 without complaint.
    """
    T = _train([(321, 1), (1, 1)])
    T.cores[1][0] = np.broadcast_to(np.zeros((1, 1, 1, 1)), (1, 28059810762433, 1, 1))
    with pytest.raises(ValueError, match=re.escape(FLINTMAX_MSG)):
        numel(T)


def test_the_upstream_probe_count_of_two_and_a_half_billion():
    """Ten 5x1 cores and eight 2x1 cores, Spinach's probe count of 2.5e9, which numel returns.

    Catches: an `intmax('int32')` bound, which refuses it.
    """
    assert numel(_train([(5, 1)] * 10 + [(2, 1)] * 8)) == 2500000000.0


def test_a_non_train_is_refused():
    """The grumble refuses what is not a tensor train."""
    with pytest.raises(ValueError, match=re.escape('this function only applies to tensor trains.')):
        numel(np.eye(2))
