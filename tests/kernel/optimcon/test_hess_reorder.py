"""Contract of `hess_reorder`, against a live MATLAB R2025b run.

`hess_reorder.m` swaps the two ordered variable dimensions of a Hessian --
`(controls, time)` becomes `(time, controls)` -- through a reshape, a permute
and a reshape back. Every reference matrix below was produced by MATLAB itself
and `hess_reorder` reproduces both **bit for bit**.

The `_grumble` table was taken the same way. The
`'K and N must be positive integers.'` clause is a VALUE test, and a type test
such as `isinstance(dim1, (int, np.integer))` is wrong for it in both
directions:

- **`bool` must be refused.** `bool` subclasses `int` in Python, so a type test
  passes `hess_reorder(H, True, 3)`, which then dies inside the body with
  `TypeError: an integer is required`. MATLAB refuses it by name, because
  `isnumeric(true)` is FALSE -- a logical is not numeric there.
- **A whole-valued float must be accepted.** MATLAB's test is `mod(dim1,1)~=0`,
  not a type test, so `hess_reorder(H, 3.0, 2)` is legal there, and here.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import hess_reorder

# fmt: off
# MATLAB: H = reshape(0:35,6,6); hess_reorder(H,3,2)
REF_K3_N2 = np.array([
    [0, 18,  6, 24, 12, 30],
    [3, 21,  9, 27, 15, 33],
    [1, 19,  7, 25, 13, 31],
    [4, 22, 10, 28, 16, 34],
    [2, 20,  8, 26, 14, 32],
    [5, 23, 11, 29, 17, 35],
], dtype=float)
# fmt: on


def _matlab_reshape(n):
    """MATLAB's `reshape(0:n*n-1, n, n)`, which fills column-major."""

    return np.arange(float(n * n)).reshape(n, n, order='F')


class TestItReproducesMatlab:
    """Bit-identical, not merely close: this is an index permutation."""

    def test_the_six_by_six_case(self):
        assert np.array_equal(hess_reorder(_matlab_reshape(6), 3, 2), REF_K3_N2)

    def test_the_twelve_by_twelve_case(self):
        """K=4, N=3. Checked element by element against MATLAB's output."""

        out = hess_reorder(_matlab_reshape(12), 4, 3)
        assert out.shape == (12, 12)
        # MATLAB's first row of hess_reorder(reshape(0:143,12,12),4,3)
        assert np.array_equal(out[0], np.array([0, 48, 96, 12, 60, 108, 24, 72, 120, 36, 84, 132], dtype=float))
        # Every element of the input survives exactly once
        assert np.array_equal(np.sort(out.ravel()), np.arange(144.0))


class TestTheReorderingIsItsOwnInverseUnderASwap:
    """Reordering K,N and then N,K returns the original."""

    @pytest.mark.parametrize(('K', 'N'), [(3, 2), (4, 3), (1, 5), (5, 1), (2, 2)])
    def test_round_trip(self, K, N):
        original = _matlab_reshape(K * N)
        assert np.array_equal(hess_reorder(hess_reorder(original, K, N), N, K), original)


class TestGrumble:
    """Seven inputs, each checked against MATLAB rather than reasoned about."""

    @pytest.mark.parametrize(
        ('label', 'K', 'N'),
        [
            ('plain ints', 3, 2),
            ('a whole-valued float', 3.0, 2),
            ('a numpy integer', np.int64(3), 2),
            ('a whole-valued numpy float', np.float64(3.0), 2),
        ],
    )
    def test_matlab_accepts_it_and_so_does_this(self, label, K, N):
        assert hess_reorder(_matlab_reshape(6), K, N).shape == (6, 6)

    @pytest.mark.parametrize(
        ('label', 'K', 'N'),
        [
            ('a logical', True, 3),
            ('a numpy bool', np.True_, 3),
            ('a fractional float', 2.5, 2),
            ('zero', 0, 2),
            ('a negative', -3, 2),
            ('a char', '3', 2),
            ('the SECOND argument, a logical', 3, True),
        ],
    )
    def test_matlab_refuses_it_and_so_does_this(self, label, K, N):
        with pytest.raises(ValueError, match='K and N must be positive integers.'):
            hess_reorder(_matlab_reshape(6), K, N)

    def test_a_logical_used_to_reach_the_body(self):
        """A logical is refused by the grumble, by name, and never reaches `reshape`.

        `isinstance(True, (int, np.integer))` is True, so a type test would let
        `hess_reorder(H, True, 3)` through to raise `TypeError` from inside
        `reshape` -- the wrong exception, from the wrong place, where MATLAB
        refuses by name.
        """

        with pytest.raises(ValueError) as excinfo:
            hess_reorder(np.arange(9.0).reshape(3, 3), True, 3)
        assert str(excinfo.value) == 'K and N must be positive integers.'

    def test_a_mismatched_hessian_is_refused(self):
        with pytest.raises(ValueError, match=r'hess must be a \(K\*N\)x\(K\*N\) matrix.'):
            hess_reorder(np.arange(9.0).reshape(3, 3), 3, 2)

    def test_a_non_matrix_hessian_is_refused(self):
        with pytest.raises(ValueError, match=r'hess must be a \(K\*N\)x\(K\*N\) matrix.'):
            hess_reorder(np.arange(6.0), 3, 2)
